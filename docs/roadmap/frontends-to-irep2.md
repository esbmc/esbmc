# Roadmap — all frontends → IREP2-native construction

## Status at 2026-10-01 (`791ed8d1b8`)

The sections below are a dated work log in the order they were written; this
block is the current state. Section numbers are cited from source comments, so
they are not renumbered.

Bars, from `python3 scripts/irep2/bars.py` (B-1 as matching lines, B-2 refined):

| frontend | B-1 lines | B-2* | adjuster flag (default off) |
|---|---:|---:|---|
| clang-c | 1 182 | 20 | `--clang-c-irep2-adjust-only` |
| clang-cpp | 651 | 1 | `--clang-cpp-irep2-adjust-only` |
| solidity | 1 413 | 44 | `--clang-cpp-irep2-adjust-only` |
| python | 6 903 | 13 | `--python-irep2-adjust-only` |
| jimple | 82 | 0 | none (native) |
| **total** | **10 231** | **78** | |

| phase | state | where |
|---|---|---|
| 0 — Option F spike | no-go for C/C++ (§36); Solidity's `sol_class` dropped (§37). What landed instead is an unreflected `irep_idt` field: `cpp_type` on the bitvector and float type kinds (§80), `cformat` on the constant kinds (#7864) | §36, §37, §80 |
| 1 — dispatcher to 100 % | done. 0 declines over 8 660 corpus tests (§29–§30); the five origin sites (§84–§86), the remaining guards (§87–§93) and the whole-body fallback (§94) are settled. `--no-irep2-native-body` is an accepted no-op. Not run: SV-COMP, other solvers | §29–§31, §84–§94 |
| 2 — W3 removal | struck (§37.3). B-4 is still not met: `cpp_expr2string.cpp`, `goto2c/expr2c.cpp`, `c_expr2string.cpp` and `clang_cpp_exception_id.cpp` read the spelling off legacy nodes | §33.4, §37 |
| 3 / 9 — Python | the census recorded 5 077 of 5 078 agreeing, but on an asserting build five CORE tests abort under the flag (`precedence2`, `github_3866{,_fail}`, `return13-fail`, `missing-return14_fail`). Re-run on 2026-11-30 with Z3: `precedence2` and `return13-fail` agree with legacy, `missing-return14_fail` agrees since `coerce_ternary_branch` takes the address of a struct arm (pinned by `irep2_ternary_struct_arm_fail`), and `github_3866{,_fail}` agree with legacy since the general assignment arm casts between a pointer and an integer (pinned by `irep2_list_gen_ptr_int{,_fail}`). `github_10124_same_type_fail` aborted ("got code, expected pointer") until `decay_array_arguments` took the address of a code-typed argument bound to a pointer parameter (pinned by `irep2_github_10124_same_type{,_fail}_codearg`). Those, an SV-COMP run and the two-solver gate stand before the default can flip. `github_7359_mixed_arity` (an untyped parameter indexed) crashed under the flag with `irep2_cast_error` in `goto_check`; the index arm now rewrites an empty-typed source to `*((T *)&base + i)` as `clang_c_adjust::adjust_index` does (pinned by `irep2_empty_source_index`). Under the flag `typecheck` returned before `prune_unreferenced_library_functions`, so all 440 library functions stayed in the GOTO program and `--show-claims` listed their claims (`github_10259_enumerate` pins their absence); the prune now runs before the branch (pinned by `irep2_prune_library_claims{,_used}`). `__ESBMC_list_eq` still unwinds without bound. `github_10501_fail` (CORE, `--unwind 4`) gave no verdict in 120 s under the flag against 1.5 s on legacy. The adjuster rewrites `&"x"` to `&"x"[0]`, and `same_object2t::do_simplify` left `SAME-OBJECT(&"x"[0], &"x")` undecided, so the key copied by `list_push` stayed symbolic and every `Counter` lookup branched (5 735 symex assignments against 1 543). `handle_symmetric_cases` now roots an element of a string literal at the literal (pinned by `irep2_counter_str_key{,_fail}` and the `same_object_fold` unit test). The earlier `list_find_index` / `values_equal` reading was a symptom of that, not a model hang. The converter is moving one kind of site at a time; entry 299 is the latest | `scope-python-irep2.md`, `scope-relational-float-reconciliation.md`, `scope-list-eq-unbounded-unwinding.md` |
| 4 — shared kit | done | §38 |
| 5 — jimple | done | `scope-jimple-irep2.md` |
| 6 — clang-c | open. The two value writes are blocked on IREP2 having no bitfield type, a struct's `methods()` not crossing the seam, and the tag symbol not existing when the value is migrated | `scope-clang-c-irep2.md` §153, §160–§162 |
| 7 — clang-cpp | B-2* is `need_vptr_init` alone. The 3 095-row census (2026-09-13) no longer holds: five of #7984's static-local tests diverge under the flag, one of them a false SUCCESSFUL | `scope-clang-cpp-irep2.md` |
| 8 — solidity | adjust-and-seam half agrees (507/507); S.3, the converter, has not started; `#sol_type` is a design decision | `scope-solidity-irep2.md` §7.38, §13.2 |

Not owned by any phase:

- §48.3's override-thunk false alarm is fixed (#8090: unnamed parameters get
  `__anon_arg<i>` base names in `add_thunk_method_arguments`) and pinned by
  `regression/esbmc-cpp/cpp/github_8090_unnamed_override{,_fail}`.
- #6759 is still open although #7633 says it fixes all eight tests.
- Umbrella #5055 still links `docs/irep2-migration.md`, the pre-move path.

> **Status: forward plan, opened 2026-08-03. This document reverses standing
> decisions by owner direction.**
> Part I's B1 ("frontends stay legacy"), Part III §14's Solidity close-out, and
> Part V's V.1a/V.2/V.6 closures all concluded that migrating frontend
> *construction* to IREP2 was not worth its cost. The project goal is now full
> frontend migration, so those conclusions are reopened as **decisions, not
> discoveries** — the arguments behind them were sound and are answered here
> (§5), not ignored.
>
> Parent record: `irep2-migration.md`. Per-frontend scopes:
> `scope-jimple-irep2.md`, `scope-clang-c-irep2.md`, `scope-clang-cpp-irep2.md`,
> `scope-solidity-irep2.md`, `scope-python-irep2.md`. Python flip scopes:
> `scope-coupled-arith-assign-conversion.md`,
> `scope-relational-float-reconciliation.md`,
> `scope-list-eq-unbounded-unwinding.md`. Deleted scopes, in git history:
> `scope-v2-w3-attribute-carriage.md` and `scope-v1k-adjuster.md` (2026-08-03),
> `scope-array-assignment-conversion.md` and `scope-c-spelling-carriage.md`
> (2026-10-01).

## 1. The goal, as a measurable bar

Per frontend `F` in {clang-c, clang-cpp, python, solidity, jimple}:

| # | Bar | Command |
|---|---|---|
| B-1 | Legacy type mentions → ~0, modulo enumerated boundary glue | `git grep -P '\b([A-Za-z_]*(exprt\|typet\|codet)\|irept)\b' -- src/F-frontend` |
| B-2 | Symbol-table writes carry IREP2 values only | `grep -rn 'set_type(\|set_value(' src/F-frontend \| grep -vc 2tc` → 0 |
| B-3 | Bodies reach `goto_convert` with no `migrate_*` back-hop | native dispatcher coverage = 100 %, round-trip deleted |
| B-4 | No `#`-attribute escape hatch into a shared pass | W3 removed, not merely seamed |

B-2's command counts the spelling of the argument, not its type: a
`symbol.set_type(t)` whose `t` is a `type2tc` still matches, because the `2tc`
token is at the declaration and not at the call. Measuring jimple's declaration
sites found this (`scope-jimple-irep2.md` §32.3) — read B-2 as an upper bound
whose lines each need inspecting, not as a count.

**jimple has met B-2** (2026-09-14), by inspection rather than by the command:
every `set_type`/`set_value` call in `src/jimple-frontend` passes an IREP2
argument, and the command still prints 7 (`scope-jimple-irep2.md` §35.2 lists
them).

B-1/B-2 are frontend-local. **B-3 and B-4 are shared** — they are one repo-wide
job each, not five. That asymmetry is the whole shape of this program: do the
two shared jobs once, then the five frontends become largely mechanical.

## 2. Baseline census (measured 2026-08-03, `f14cd73ff8`)

| frontend | legacy mentions | IREP2 (`*2tc`) | LOC | construction state |
|---|---:|---:|---:|---|
| python | 5 547 | 806 | 79 282 | partially native (Part V) |
| clang-c | 971 | 49 | 13 783 | legacy + isolated IREP2 |
| clang-cpp | 626 | **0** | 7 394 | fully legacy |
| solidity | 1 420 | **0** | 23 589 | fully legacy |
| jimple | 176 | **0** | 3 259 | fully legacy |

The three zeros are real: those frontends construct no IREP2 node at all and
rely entirely on `migrate_expr`/`migrate_type` at the symbol-table seam. Note
jimple's 176 is small because the frontend is small, not because it is nearly
done — normalise by LOC before reading these as effort.

## 3. The W1 wall is stale — this is the finding that makes the program tractable

`irep2-migration.md` §V.1's wall table states:

> **W1 (P1)** — IREP2 has the flat goto-level code kinds … but **no structured
> CF kinds** (`ifthenelse`/`while`/`for`/`switch`/`break`/`continue`/`label`).

**That is no longer true and has not been since #5265** ("V.4.0: add structured
control-flow code kinds"). `src/irep2/expr_kinds.inc:129-139` defines
`code_ifthenelse2t`, `code_while2t`, `code_dowhile2t`, `code_for2t`,
`code_switch2t`, `code_break2t`, `code_continue2t`, `code_label2t`,
`code_switch_case2t`, `code_assert2t`, `code_assume2t`. They have forward and
back `migrate` arms (`src/util/irep/migrate.cpp`), and `goto_convert` consumes
them natively via `convert_native_rec`
(`goto-programs/goto_convert_functions.cpp:254`), with a **per-function**
fallback to the legacy round-trip for unsupported shapes — currently ≈78.7 % of
functions native on the `esbmc-cpp` census.

The consequence is large. Every prior "frontends stay legacy" argument rested
partly on W1: a frontend *could not* build a body natively because the
representation for `if`/`while`/`switch` did not exist. It exists. What remains
of W1 is not a representation gap but **dispatcher coverage** — a finite,
enumerable list of shapes `convert_native_rec` returns `false` on. That is
ordinary work with a measurable completion criterion, not an architectural wall.

**Action:** §V.1's W1 row must be corrected in the parent document (§9 below).
Any planning that still treats W1 as "IREP2 cannot represent structured CF" is
working from a stale premise.

## 4. The four walls, re-grounded at `f14cd73ff8`

| Wall | Original statement | State now | Remaining work |
|---|---|---|---|
| W1 | no structured CF kinds in IREP2 | **dissolved as stated** (§3) | drive `convert_native_rec` to 100 %, then delete the round-trip |
| W2 | `member2t`/`index2t` assert a resolved source | **dissolved as a construction blocker**, with a standing obligation | the relaxation is repo-wide, but it is conditional — see below |
| W3 | `#cpp_type`/`#member_name`/`#cformat` read off legacy nodes by shared passes | **seamed, not removed** (Option D, #6569/#6570) | carriage — §5, the one genuine design problem left |
| W4 | counterexample printer consumes the attributes | untouched, deferred | falls out of W3 if W3 is solved by a typed field |

Two of four walls are gone, one is reduced to a coverage exercise, and one is a
real design problem. That is a materially better starting position than the
Part V close-out implies.

**W2's obligation, stated because it is a per-frontend cost.** The relaxation
(`irep2_expr.h:1549-1570`) permits a `symbol_id` source **only as a transient
pre-resolution state**, and the comment is explicit that "the adjuster MUST
follow it to a struct before symex" — the strong invariant is re-enforced
post-adjust, not dropped. So the *representation* is repo-wide, but the
*obligation* is not: every frontend that builds `member2t`/`index2t` before type
resolution needs a resolve pass of its own, or must reuse one. Python's is
`python_adjust`. Budget one per frontend in Phases 5-9, and note that the assert
is `#ifndef NDEBUG` — an unresolved source will pass a `RelWithDebInfo` build
silently and fail in symex, which is gate G4's reason for existing.

## 5. The one real wall — value-carried metadata (W3 and Solidity's Q-S1)

### 5.1 Why the recorded closures are right about the mechanism

Part III §14 (Q-S1) and `scope-v2-w3-attribute-carriage.md` §3 independently
established the same fact, and it is not in dispute: **these attributes are read
off transient type values with no symbol in scope.** `cpp_expr2string.cpp:138`
reads the type currently being printed, reached recursively through
`convert(src.subtype())`. `solidity_convert_decl.cpp` reads `get_sol_type(t)`
off a local `typet t` before any symbol exists. A side table keyed by symbol id
— §V.2's prescribed design — cannot serve either. That finding stands.

The options considered, and their recorded verdicts:

| Option | Carries with the value? | Recorded verdict |
|---|---|---|
| A — symbol-keyed side table | no | not viable (Q-S1) |
| B — value-bundled wrapper over `type2tc` | yes | viable, rejected on cost; recreates attribute flexibility |
| C — extend `type2t` with a spelling field | yes | rejected: "pushes presentation concerns into the verifier IR" |
| D — encapsulate writers, leave carriage legacy | n/a | **taken**; does not move B-4 |

### 5.2 Option F — a closed typed field, which is not Option C

Both rejections of B and C rest on the same objection: *do not reinstate the
open, string-keyed attribute flexibility IREP2 abolished.* That objection is
correct against a generic map. It does **not** apply to a closed enum, and two
measurements say a closed enum suffices:

- **Solidity's classification is already a closed `enum class`** —
  `SolType` at `solidity-frontend/solidity_grammar.h:484`. It is stringified
  only to cross the `irept` boundary. Restoring it to a typed field removes a
  serialization step rather than adding an escape hatch.
- ~~**`#cpp_type`'s value domain is the C type-keyword set** — the writers emit
  `"bool"`, `"signed_char"`, `"unsigned_char"`, `"void"` and a `c_type` variable
  drawn from the same finite vocabulary. It is an enum wearing a string.~~
  **Refuted 2026-08-08, see §32.1.** The `c_type` variable is drawn from LLVM's
  builtin-type list, not from a type-keyword vocabulary: 83 distinct values, 56
  of them ARM SVE names. It is not an enum wearing a string.

So the third option the record never separated out:

> **Option F.** Add a **closed, typed, optional** classification field to the
> specific `type2t` kinds that need it — not a generic attribute map, not a
> wrapper struct. `enum class c_spelling` on the integer/float kinds;
> `enum class sol_class` on the kinds Solidity tags. Absent by default, ignored
> by every solver backend, exhaustively switchable.

**Why this is legitimate where C was not.** C was framed as pushing
*presentation* concerns into the verifier IR, and for `cpp_expr2string` and
`goto2c/expr2c` that framing is right. But it is incomplete:
`clang_cpp_adjust_expr.cpp:582` uses `#cpp_type` to **build exception type ids
for catch matching**. That is semantics, not presentation — a C++ program's
observable behaviour depends on it. Metadata that catch-matching depends on
belongs in the typed IR by the migration's own governing rule that verification
correctness outranks implementation convenience. The presentation readers then
ride along for free.

**The honest price**, which must not be glossed: IREP2's type system stops being
purely structural. Two types identical in width and signedness may now differ in
a spelling field. Every equality, hashing and canonicalisation path over
`type2t` must decide whether the field participates — and the answer is almost
certainly **no** (it must not, or `long` and `long long` stop unifying in the
solver and verdicts change). That asymmetry is a sharp edge and needs an
explicit invariant plus a test that pins it.

**Option F is a spike before it is a plan** (Phase 0 below). If the equality
asymmetry proves unmanageable, fall back to Option B for Solidity only and
accept that B-4 closes for C/C++ but not Solidity.

> **The spike came back the other way round — see §36.** The equality asymmetry
> this paragraph hedges against is *not* the problem (§16 retired it). The
> domain is. So the fallback splits the opposite way to what is written here:
> Option F fits **Solidity**, whose classification is genuinely a closed enum,
> and not C/C++, whose spelling domain is open.

## 6. Phased program

Ordered by dependency. Phases 1 and 2 are shared and unlock everything else;
5-9 are per-frontend and parallelisable once 1 and 2 land.

### Phase 0 — Option F spike (gate for the whole B-4 half)
Prototype `enum class c_spelling` on `signedbv_type2t`/`unsignedbv_type2t`.
Answer three questions and stop: does the field participate in `type2t`
equality/hash (expected: no)? Does exception catch-matching still work off the
typed field? Does the whole `esbmc-cpp` suite hold verdict **and
counterexample-text** parity? Deliverable: a go/no-go with measurements.
*Accept:* a recorded answer either way. A no-go re-routes §5.2 to Option B, it
does not stall the program — Phases 1, 3-9 are independent of B-4.

### Phase 1 — drive `convert_native_rec` to 100 % (closes W1, shared)
Instrument the dispatcher to log every `(kind, shape)` it declines, run the full
corpus, and work the resulting histogram down. This is the highest-value phase:
it is mechanical, measurable, benefits all five frontends at once, and its
completion criterion is a number reaching zero.
*Accept:* 0 fallbacks corpus-wide; then delete the round-trip and the fallback
path in the same PR that proves it unreachable.

### Phase 2 — W3 carriage removal (closes B-4, shared)
Only if Phase 0 says go. Land `c_spelling`/`sol_class` as typed fields, repoint
the four readers, delete the `irept` accessors. Option D already gave one
repoint-point per attribute, so this is now a small diff at a single seam — the
work Option D was explicitly designed to make cheap.

### Phase 3 — finish the Python flip
Phases 2-3 of `scope-coupled-arith-assign-conversion.md`, plus the two ownerless
mechanisms that block it (§9.4's second mechanism; the array-typecast class of
§14). Each needs its own scope doc. Python is the pathfinder: it is the only
frontend with construction experience, so its remaining defects are the ones the
other four will hit.

### Phase 4 — extract the reusable construction kit
Before touching a second frontend, factor what Python learned into shared
helpers: the width-reconciliation idiom (`c_implicit_typecast_arithmetic` on
`expr2tc`), the resolved-source `ns.follow` pattern, the operand-surgery recipe.
Without this, four frontends re-derive the same lessons at four times the cost.

### Phases 5-9 — per-frontend migration, in this order
**5. jimple** (176 mentions, 3 259 LOC) — smallest surface, no operational-model
complication, lowest blast radius. The pathfinder for the kit.
**6. clang-c** (971, already 49 IREP2) — has a partial head start.
**7. clang-cpp** (626) — small but highest semantic density; owns catch-matching
and `clang_cpp_adjust`, which every other frontend's output passes through.
**8. solidity** (1 420) — gated on Phase 2's `sol_class` outcome. If Phase 0 said
no-go, this is where the program's scope is formally cut.
**9. python** (5 547) — largest, and deliberately last so it inherits every
lesson, exactly as §V.1 reframed it.

Each of 5-9 opens its own `scope-<frontend>-irep2.md` at start, following the
established scope-doc pattern: census, phased decomposition, gates, risks.

## 7. Gates (every phase)

| # | Gate |
|---|---|
| G1 | Verdict parity on the affected suites, dual-solver (Bitwuzla + Z3) |
| G2 | Counterexample **text** parity — asserted verbatim by `test.desc` regexes; W3/W4 readers make this load-bearing |
| G3 | `--goto-functions-only` A/B, normalised per the recorded harness rules (§8) |
| G4 | Asserts-on (`DebugOpt`) build — `assert_*_consistency` is `#ifndef NDEBUG` and a `RelWithDebInfo` build compiles it out; ill-formed IR passed every local gate once already |
| G5 | `esbmc-solidity` rides **Linux CI** — macOS has no `solc` and stubbed `sol64` models |

**Inherited harness rules — non-optional.** Every census on this track has been
invalidated at least once by harness artifacts. Reuse them verbatim:

1. Normalise every temp *name*, not just temp paths
   (`s@esbmc[-._][A-Za-z0-9._-]*@TMPD@g`) — several spellings exist and partial
   normalisation reports ~90 % false divergence. Do not anchor on a leading
   slash: `--gcc-nested-functions` synthesises `esbmc-nested.<hash>.c`, which
   appears inside a symbol id with no path separator (§20.3).
2. Strip timing lines (`completed in:|time:|Runtime|Elapsed`) — 46 false
   divergences out of 106 from `0.000s` vs `0.001s` alone.
3. Exclude or serialize `--k-induction-parallel` tests — UNSTABLE against
   themselves.
4. Skip tests whose `test.desc` already passes the flag under test — boost
   throws `multiple_occurrences`.
5. Minimum-size guard (`< 200 bytes → SKIP`) — two collapsed error lines
   otherwise count as a match.
6. Sample dense and unbiased; stride-20 missed a 0.5 % defect rate entirely.
7. **When a divergence survives, run the baseline against itself before
   attributing it to the patch.** That control is what settled `cpp_sum_class`.
8. **Probe the invariant you depend on, not a proxy for it**, and prove the probe
   fires on known-bad input before trusting a zero. A probe measuring a narrower
   condition than its invariant reported "0 firings" for a violation that CI then
   caught.

## 8. Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | Option F's spelling field leaks into `type2t` equality and silently changes verdicts | Phase 0 answers this first; explicit invariant + a pinning test |
| R2 | Five frontends re-derive Python's lessons independently | Phase 4 exists solely to prevent this; do not start Phase 5 before it |
| R3 | Partial migration is tracked as progress | B-1..B-4 are all-or-nothing per frontend, as V.5's deferral argument established: migrating 10 of ~159 kinds removes **zero** back-hops |
| R4 | Solidity's metadata proves genuinely open, not enum-shaped | Cut scope to four frontends; record it, do not let it stall the rest |
| R5 | The program stalls mid-way, leaving frontends in a worse hybrid state than pure legacy | Each phase is independently valuable and independently revertible; Phase 1 alone is a net win even if nothing else lands |

## 9. What this reverses, and required parent-document edits

Three recorded conclusions are superseded **by decision**:

- **B1** (Part I, "frontends stay legacy") — reopened.
- **Part III §14** ("the Solidity frontend stays legacy by design") — reopened,
  conditional on Phase 0.
- **Part V's V.1a/V.2/V.6 closures** — reopened; V.2's blocker is now Option F,
  not the refuted Option A.

And one is superseded **by fact**, independent of the goal change:

- **§V.1's W1 row is stale** (§3). It should be corrected regardless of whether
  this program is prosecuted, because it misstates the tree.

## 10. Honest sizing

No total estimate is given, deliberately — the Part V record shows what happens
when a multi-phase program is sized before its keystone spike returns. What can
be sized:

| item | estimate | confidence |
|---|---|---|
| Phase 0 spike | days | high — bounded, one question |
| Phase 1 (dispatcher to 100 %) | weeks | medium — histogram is measurable but its tail is unknown until instrumented |
| Phase 2 (W3 removal, post-Option D) | days | high — one seam, four readers |
| Phases 5-9 | unknown until Phase 4 | low — Phase 5 (jimple) is the calibration run |

**The recommended first action is Phase 1, not Phase 0.** It is independent of
the Option F question, benefits all five frontends whether or not the rest of
the program proceeds, and its output — the declined-shape histogram — is the
single most informative artefact available about how far frontend construction
actually is from native.

## 11. Phase 1 — what it measured (2026-08-03)

§10 called the declined-shape histogram "the single most informative artefact
available". It was produced; this section records it, the eight patches it
drove, and the two bounds the work discovered. §1-§10 are the forward plan,
unchanged.

### 11.1 The census, and the cascade correction

`convert_native_rec`'s `return false` sites were instrumented with a
`__LINE__`-tagged logger and the `esbmc-cpp/cpp` suite run under
`--goto-functions-only` (sound here: the dispatcher runs before symex, and it
takes each test off its solve timeout).

**The first ranking was wrong, and the correction is the reusable part.**
Ranking by raw count puts `code_block` first at 13 799 — but a block declines
only because a child did. Sites split into:

- **cascade** — `code_block`, `code_while`, `code_dowhile`, `code_switch`,
  `code_switch_case`, and 3 of 4 `code_for` sites. They clear for free when the
  genuine causes do, and fixing them directly is wasted work.
- **genuine** — everything else.

Classify before picking a target: a site is cascade if its guard tests the
result of a nested `convert_native_rec`. Ranking cascade sites by count sent
one iteration at `code_while` before the handler was read; `code_while` already
lowers side-effecting conditions natively and has no genuine cause of its own.

### 11.2 Result

| | declines (stride-4 `esbmc-cpp`) |
|---|---:|
| baseline | 28 243 |
| after the eight patches below | **1 324** |

**−95.3 %.** Of the 1 324 remaining, all but ~160 were cascade; the last genuine
leaf was the scope-leak check, which the final two patches target. All eight
branches merge into one another with **zero conflicts**.

| PR | site | share of its kind |
|---|---|---|
| #6668 | `code_return`, side-effect value | 100 % |
| #6671 | `code_ifthenelse`, side-effecting guard | 76 % |
| #6672 | `code_decl`, static/code-typed/array | 100 % |
| #6674 | `code_expression`, top-level ternary or nil | 100 % |
| #6677 | `code_function_call`, bodyless callee | 100 % |
| #6678 | `code_assign`, generic rhs guard | 100 % |
| #6679 | `code_ifthenelse`, leaked scope-exit state | the last genuine leaf |
| #6681 | `code_while`/`code_for`, body did not convert | cascade collapse |

Five of the eight censuses landed **100 % on a single guard**. Census before
patching: the distribution is far more concentrated than reading the handler
suggests.

### 11.3 The delegation pattern, and its two bounds

Not one fix reproduced a construct natively. Every one routed the decline to
the legacy converter that already owns that statement's lowering
(`convert_return`, `convert_ifthenelse`, `convert_decl`, `convert_expression`,
`convert_function_call`, `convert_assign`) — the route the try/catch handler
established. The soundness argument is uniform: **on the fallback path that
same function converted the statement anyway**, so the emitted instructions are
unchanged; what changes is that the *rest of the function* stays native.

The pattern has two bounds, both found by the A/B gate and neither visible to
the regression suite:

1. **Delegating after a partial native attempt drifts temp numbering.** The
   abandoned attempt has already allocated from the shared `tmp_symbol`
   counter, so the delegated conversion numbers its temps one past it — 20 of
   51 sampled tests diverged on `tmp$N`. Fix: snapshot `tmp_symbol.counter`,
   `context.mark()` and `targets` before the attempt and restore before
   delegating, exactly as `convert_function` does on a whole-function fallback.
2. **The snapshot must precede *everything* the handler lowers, not just the
   body.** A side-effecting loop condition allocates temps through
   `generate_conditional_branch`; a snapshot taken after it leaves those in
   place and 17 of 51 tests still diverged. Taken at the top of the handler,
   0 diverge.

Delegations added *before* any native attempt (#6668, #6672, #6674, #6677,
#6678) need neither.

### 11.4 Gates that earned their place

- **`--goto-functions-only` A/B against `--no-irep2-native-body`** — compares
  the native path with the pure-legacy path on the *same* binary, so it needs
  no control build. This is what caught both bounds above. Byte-identical GOTO
  is a stronger claim than verdict parity: no `test.desc` asserts temp names,
  so all three near-misses would have passed the whole suite.
- **Prove the A/B discriminates** before trusting a zero: under the census env
  var the native arm must log declines and the legacy arm none. A test with no
  declines proves nothing either way.
- **Probe that a regression test reaches the fixed site.** Three candidate
  tests fired the delegation zero times — clang decomposes `x = y++` and
  `p = new int(9)` before goto-convert, and wraps a single-statement branch in
  an implicit block. The shapes that reach these sites arrive through the
  container operational models, so the tests that pin them use `std::vector`.
  A passing test is not evidence it exercises the patch.

### 11.5 What remains

- The `esbmc-cpp` corpus is drained to the assert-fold sites (~4 declines).
  **Phase 1's "0 fallbacks corpus-wide" is not yet claimable**: only
  `esbmc-cpp` has been censused. The C, Python, Solidity and Jimple suites
  exercise different frontends and may reach sites this corpus never did.
- Only then does deleting the round-trip and the fallback path become the
  measurable next step §"Phase 1" describes.

## 15. Solidity and Jimple are not measurable here; Python re-censused (2026-08-04)

§13.5 left three suites open. Two cannot be measured on this machine, and the
third was re-measured after the §14 investigation produced a working fix.

### 15.1 Solidity and Jimple — blocked, not zero

| suite | attempt | outcome |
|---|---|---|
| `esbmc-solidity` | tests ship pre-generated `.solast`, so `solc`'s absence is not itself fatal | **conversion fails** — `ERROR: \`' is not a goto-binary`. Nothing is converted, so a decline census measures nothing |
| `jimple` | — | **frontend not built**: `ERROR: frontend for Jimple was not built on this version of ESBMC` |

A first pass reported "14 Solidity tests, 0 declines". **That figure is void** —
zero because nothing ran, not because nothing declines. It is recorded here
because it is exactly the failure mode §12.3's methodology note and §14.2's rule
are about: a census must show the thing under test executed before its zero
means anything. Both suites need Linux CI (Solidity) or a build with
`-DENABLE_JIMPLE_FRONTEND=On` (Jimple).

**Superseded for Solidity (2026-09-11).** With `ENABLE_SOLIDITY_FRONTEND=On` the
suite runs locally: `ctest -L esbmc-solidity` is 523 of 525, the other two being
`KNOWNBUG` rows that now pass. Tests ship a pre-generated `contract.solast`, and
their flags line names it, so `solc` is not needed. Phase 8 is therefore
measurable and is opened at `scope-solidity-irep2.md`. Jimple's blocker is not
re-tested here, though the same build has `ENABLE_JIMPLE_FRONTEND=On` and 26
`jimple` tests.

### 15.2 Python, re-censused with the §14 fix

The docstring-location fix (#6695) applied, same instrumentation, the five tests
the earlier samples covered:

| | before (§13) | after #6695 |
|---|---:|---:|
| declines per test | ~75 | **~27** |
| `code_expression` (unlocated statement) | 93 / 225 | **0** |

**The dominant site is gone entirely.** What remains, ranked:

| site | count | class |
|---|---:|---|
| `code_block` | 67 | cascade |
| `code_ifthenelse` — then-branch scope-exit leak | 30 | genuine |
| `code_ifthenelse` — else-branch scope-exit leak | 25 | genuine |
| `code_ifthenelse` — then-branch cascade | 10 | cascade |
| `code_assert` | 2 | genuine |

### 15.3 The remaining Python residue is already fixed, pending merge

The two genuine `code_ifthenelse` sites — 55 of the 57 genuine declines — are
**precisely what PR #6679 addresses**: it delegates a branch that leaks
scope-exit state instead of failing the walk, with the `tmp_symbol`/`context`/
`targets` rollback that made it byte-identical. #6679 is open at the time of
writing; the rest of the dispatcher series has merged.

So the Python picture after #6695 and #6679 together should be dominated by
cascade alone, with `code_assert` the only genuine site left in this sample.
**That is a prediction, not a measurement** — it needs re-running once #6679
lands.

### 15.4 Phase 1 exit criterion

| suite | status |
|---|---|
| `esbmc-cpp` | drained; residue is the assert-fold |
| `esbmc` (C) | drained; 4 declines / 60 tests |
| `python` | dominant site fixed (#6695); residue predicted to clear with #6679 |
| `esbmc-solidity` | **not measurable here** — needs Linux CI |
| `jimple` | **not measurable here** — frontend not built |

"0 fallbacks corpus-wide" remains unclaimable, but for a different reason than
in §13: the C-family and Python causes are addressed or identified, and what
blocks the claim now is **measurement access to two frontends**, not unknown
defects.

**Superseded by §18 (2026-08-05).** Both frontends *are* measurable on an
ordinary Linux box — Solidity needs no `solc`, Jimple only a build flag. What
measuring them found replaces the access blocker with a sharper one: Solidity
reaches zero declines and still fails the byte-identity A/B on every test
sampled.
## 16. Option F spike — Phase 0 answered from the tree (2026-08-04)

§6 Phase 0 gates the whole B-4 half of this program on prototyping Option F and
answering three questions. §5.2 called the equality asymmetry "a sharp edge" and
the phase's first question. **Two of the three are answered by reading the tree,
and the answer is favourable enough that the prototype is smaller than sized.**

### 16.1 Does the field participate in equality and hashing?

**No — provided it is omitted from the kind's `fields` tuple, and there is a
compile-time-checked mechanism for saying so.**

Every IREP2 kind declares e.g.

```cpp
static constexpr auto fields = std::make_tuple(&signedbv_type2t::width);
```

and `cmp`/`crc`/`hash`/`tostring` are generated over exactly that tuple
(`irep2.h:1050-1075`). A member absent from it does not enter value identity.

`fields_cover_class<K>()` would normally reject a missed member at compile time
— but the codebase already provides the escape for deliberate exclusions:

```cpp
static constexpr std::size_t excluded_field_bytes = sizeof(locationt);
```

`irep2.h:1077-1088` documents the rationale, and it is **the same rationale
Option F needs**:

> Source locations must travel with the statement for `goto_convert`, but must
> not enter value identity.

Substitute "spelling" for "source location" and that is Option F. The mechanism
is in use at eight sites in `irep2_expr.h` (the V.4 structured-CF kinds,
`code_block2t`'s `end_location`, `if2t`'s ternary position, the loop kinds'
`pragma_unroll_count`).

### 16.2 Is the spelling lost when two types compare equal?

**No — IREP2 does not intern or hash-cons types.** A grep for a type cache /
interning / hash-consing in `irep2_type.h` and `irep2.cpp` returns nothing; the
`fields`-derived hash exists for hashing containers, not for deduplicating
nodes. So two `signedbv_type2t`s of the same width with different spellings are
distinct objects that merely compare equal — each keeps its own spelling.

This was the risk §5.2 raised implicitly ("two types identical in width and
signedness may now differ in a spelling field") and it does not materialise.

### 16.3 What is still to be prototyped

Question 3 — verdict **and counterexample-text** parity over `esbmc-cpp` — still
requires the prototype and a run. Nothing above substitutes for it. But the two
design risks that made Option F look speculative are retired:

| §5.2 concern | status |
|---|---|
| the field leaks into `type2t` equality and changes verdicts | **retired** — omit from `fields`, declare `excluded_field_bytes` |
| `long` vs `long long` stop unifying in the solver | **retired** — same mechanism; they remain equal and unhashed apart |
| spelling lost to canonicalisation | **retired** — no interning |
| presentation concerns in the verifier IR | unchanged, and answered on merit in §5.2: `clang_cpp_adjust_expr` uses `#cpp_type` for **exception catch-matching**, which is semantics, not presentation |

**Revised sizing for Phase 0:** the spike is now "add one excluded field to two
kinds, repoint one reader, run the suite" rather than "discover whether the type
system can tolerate this at all". §10's "days, high confidence" stands, and the
no-go branch it hedged against is much less likely.
## 13. The Python suite censused — and it is not like C (2026-08-04)

§12.3 named Python as the notable remaining gap: the largest frontend and the
converter furthest from the C/C++ path. It was measured, and §11.5's warning
that the other frontends "may reach sites this corpus never did" is **confirmed
in the strongest form so far**.

### 13.1 Result

Two independent stride samples over `regression/python`, all eight dispatcher
patches applied, each test replaying its own `test.desc` flags (§12.3's
methodology note). ~7 tests, **480 declines**:

| site | count | class |
|---|---:|---|
| `code_block` (cascade) | 249 | cascade |
| **`code_expression` — statement with no usable location** | **200** | **genuine, dominant** |
| `code_ifthenelse` — lone-`assert(false)` fold | 30 | genuine, shared with C/C++ |
| `code_assert` | 1 | genuine |

**~75 declines per test**, against **4 declines across 60 tests** for C. Python
is not close to drained; C effectively is.

### 13.2 The dominant site

```cpp
// The OTHER carries the statement location directly; without a usable one
// the legacy path would instead locate it at an enclosing block.
if (expr_stmt.location.is_nil() || expr_stmt.location.get_file().empty())
  return false;
```

An expression statement with **no usable source location** declines outright.
That is rare in C and C++, where nearly every statement comes from a source
line — and common in Python, whose converter emits synthetic statements
(operational-model calls, desugared constructs) carrying no location.

This is the clearest vindication of §11.5's refusal to extrapolate from one
suite: eight patches tuned on C++ drove that corpus down 95 % and left C at
essentially zero, while Python's single largest cause was never touched because
C++ never produced it.

### 13.3 Candidate fix, not yet attempted

The sibling branch immediately above it already threads `inherited` down for
exactly this problem, and the handler has `effective_location(expr_stmt.location,
inherited)` available. Using it here instead of declining is the obvious
candidate.

It is **not** a free change: it assigns a location where the legacy path would
have used the enclosing block's, so it must be gated on the byte-identical
`--goto-functions-only` A/B rather than verdict parity — location fidelity is
the whole subject of the W1-loc work, and `restore_value_locations` exists
because of it.

### 13.4 Sample size

~7 tests across two independent stride samples, consistent between them. Small,
and the reason is recorded rather than hidden: each Python test spawns the
parser subprocess and the dev machine was contended throughout. The *ranking* is
unambiguous at this size — one site is 200 of 231 genuine declines — but the
absolute per-test figure should be re-measured on a quiet machine before it is
quoted as a corpus rate.

### 13.5 Phase 1 exit criterion

| suite | censused | result |
|---|---|---|
| `esbmc-cpp` | yes | 28 243 → ~1 324, residue = assert-fold |
| `esbmc` (C) | yes | 4 declines / 60 tests |
| `python` | **yes, here** | ~75 declines/test; one dominant unfixed site |
| `esbmc-solidity` | no | macOS-blocked; rides Linux CI |
| `jimple` | no | — |

Phase 1 is **not** near its exit criterion. C and C++ are drained; Python has a
large, single, well-localised cause that no existing patch addresses.

## 14. §13.3's candidate fix is refuted (2026-08-04)

§13.3 proposed using `effective_location(expr_stmt.location, inherited)` instead
of declining, on the reasoning that the sibling branch already threads
`inherited` for exactly this problem. **It was implemented and it never fires.**

### 14.1 The measurement

A probe placed inside the new branch — printing only when the statement's *own*
location is unusable, i.e. exactly the case the change exists to serve — was run
on `casting31`, one of the tests the §13 census recorded at ~75 declines:

| build | firings |
|---|---|
| master + the change | **0** |
| all eight dispatcher patches + the change | **0** |

Zero in both. So `effective_location` returns something equally unusable:
**these statements have no usable location anywhere in their ancestry**, not
merely none of their own. The guard still declines, and the change is dead code.

### 14.2 The gate that nearly passed it

The change was A/B'd first and came back **byte-identical on six tests,
including all three of the decline-heavy ones**. That looked like a clean
behaviour-preservation result. It was vacuous: the output is identical because
the code never ran.

This is the same trap recorded at §11.4 and hit repeatedly on this track — *a
passing gate is not evidence unless the thing under test is shown to execute*.
Byte-identity is especially prone to it, because a no-op scores perfectly.
**Probe that the change fires before, not after, running the A/B.**

### 14.3 What this means for the Python residue

The dominant Python site is not a location-plumbing gap. Whatever emits these
statements gives them no location and places them where no enclosing statement
has one either. So the fix must either:

1. give the synthetic statements a location at the point the Python converter
   emits them — the OM-call and desugaring sites; or
2. reproduce what the legacy path does for a wholly unlocated OTHER, which the
   §13.2 comment says is to locate it at an enclosing *block* — a construct the
   dispatcher does not track, and which `inherited` evidently is not.

Option 1 is the more promising and is frontend work, not dispatcher work.
Neither has been attempted.

`fix/native-expr-inherited-location` (#6692) should be closed unmerged: it is
inert by measurement.
## 12. The C suite censused (2026-08-04)

§11.5 recorded that "0 fallbacks corpus-wide" was **not** claimable because only
`esbmc-cpp` had been measured, and that the other frontends "may reach sites
this corpus never did". The C suite has now been measured, with all eight
dispatcher patches applied.

### 12.1 Result

**60 `regression/esbmc` tests, 4 declines in total.**

| site | count | class |
|---|---:|---|
| `code_block` | 2 | cascade from the two below |
| `code_label` — the `--error-label` shape | 1 | genuine, flag-specific |
| `code_ifthenelse` — the lone-`assert(false)` fold | 1 | genuine |

Against a 28 243-decline `esbmc-cpp` baseline before the patches, C lands at
essentially zero. **The patches were developed entirely against C++ and drain C
too** — expected, since `convert_native_rec` is frontend-agnostic, but worth
measuring rather than assuming, which is what §11.5 refused to do.

### 12.2 The residue is the same class in both suites

- **the assert-fold** — `generate_ifthenelse` folds a branch that reduces to a
  lone `assert(false)` into the guard; the dispatcher declines rather than
  reproduce the fold. Present in both suites.
- **`--error-label`** — `convert_label` turns a matching label into an
  `ASSERT(false)` carrying property metadata. Fires only under that flag, so it
  is invisible to any census that does not replay `test.desc` flags. It never
  appeared in the C++ corpus.

Both are candidates for the same statement-local delegation the eight patches
use; neither is a representation gap.

### 12.3 What the Phase 1 exit criterion still needs

| suite | censused | result |
|---|---|---|
| `esbmc-cpp` | yes | 28 243 → ~1 324, residue = assert-fold |
| `esbmc` (C) | yes | 4 declines / 60 tests |
| `python` | **yes, here** | ~75 declines/test; one dominant unfixed site |
| `esbmc-solidity` | no | macOS-blocked; rides Linux CI |
| `jimple` | no | — |

Phase 1 is **not** near its exit criterion. C and C++ are drained; Python has a
large, single, well-localised cause that no existing patch addresses.
| `esbmc` (C) | **yes, here** | 4 declines / 60 tests |
| `python` | no | — |
| `esbmc-solidity` | no | macOS-blocked (no `solc`); rides Linux CI |
| `jimple` | no | — |

Python is the notable gap: the largest frontend, and the one whose converter
differs most from the C/C++ path. "0 fallbacks corpus-wide" cannot be claimed
until all four are measured — and per §11.5 that claim is the precondition for
deleting the round-trip and the fallback path.

**Methodology note.** Replay each test's own `test.desc` flags. The
`--error-label` site is invisible otherwise, and it is one of only two genuine
sites C has left.


## 17. Post-series census — §15.3's prediction confirmed (2026-08-04)

§15.3 predicted that with #6679 merged, Python's two `code_ifthenelse`
scope-leak sites — 55 of its 57 genuine declines at the time — would clear, and
flagged it explicitly as a prediction rather than a measurement. The whole
dispatcher series is now on master. Measured.

### 17.1 Result

Five Python tests, current master, all eight dispatcher patches merged:

| site | count | class |
|---|---:|---|
| `code_block` | 197 | cascade |
| **`code_expression` — statement with no usable location** | **155** | genuine |
| `code_ifthenelse` — lone-`assert(false)` fold | 25 | genuine |
| `code_assert` | 2 | genuine |

**Both scope-leak sites are gone.** The only `code_ifthenelse` decline left is
the assert-fold — the same residue C and C++ carry (§12.2). §15.3's prediction
holds.

### 17.2 The dominant cause is fixed but unmerged

`code_expression` at 155 is the unlocated-statement site §13 identified, and
**#6695 takes it to zero** — measured at 31 → 0 on `casting31`. It is open at
the time of writing. So the top Python decline cause on master today is
addressed by a pending PR, not by undiagnosed work.

Projected residue once #6695 lands: the assert-fold and `code_assert`, plus
cascade. That is the same shape C and C++ already reached, and it would mean
**all three C-family/Python suites are drained to the same two narrow sites.**

### 17.3 Caveat on comparing censuses

Numbers from different configurations are not directly comparable. Fixing one
site changes what is *reachable*, so a later site's count can rise even as the
program improves — more statements convert natively, so more branches are
attempted and more of them get the chance to decline. Compare like with like:
same tests, same patch set, and prefer the per-site breakdown over the total.

## 18. Solidity and Jimple censused — and a defect the decline metric cannot see (2026-08-05)

§15.4 lists both frontends as **"not measurable here"** and §11.5 makes that the
reason "0 fallbacks corpus-wide" stays unclaimable. Both are measurable, on an
ordinary Linux dev box, and both have now been measured.

### 18.1 Why they were thought unmeasurable, and why that was wrong

| frontend | §15 reason | actual |
|---|---|---|
| `esbmc-solidity` | needs `solc`, so "rides Linux CI" | **`solc` is not needed.** Every test ships a committed `contract.solast` — `test.desc` line 2 names the AST, not the `.sol`. `--sol contract.sol` supplies source mapping only |
| `jimple` | "frontend not built" | a build configured with `-DENABLE_JIMPLE_FRONTEND=On` runs the suite; no JDK invocation is involved at verify time, the `.jimple` is the input |

The blocker was a property of the machine §15 was written on, not of the
suites. Neither suite needs CI.

### 18.2 Jimple — 15 tests, 24 declines, one genuine site

Whole suite, each test replaying its own `test.desc` flags:

| site | count | class |
|---|---:|---|
| `cpp_throw` | 12 | **genuine** |
| `code_block` | 12 | cascade from the above |

**1.6 declines per test** — the C profile (§12.1), not the pre-#6695 Python one.

The genuine site is new: a **bare** `code_cpp_throw2t` *statement*.
`convert_native_rec`'s `code_expression` arm already delegates a throw to the
legacy `convert()` when it arrives wrapped in an expression statement
(`goto_convert_functions.cpp:448-456`) — that is what #6295 added. The
Jimple frontend emits the throw as a statement in its own right, which no arm
claims, so it reaches the unsupported-kind fallback and takes the whole
function with it. §11.5 predicted exactly this: "may reach sites this corpus
never did".

The fix is the same statement-local delegation the eight merged patches use.
Not attempted here.

### 18.3 Solidity — 0 declines, and that is the misleading part

26-test stride sample: **0 declines**. Every function body converts natively.
By the metric §12/§13/§17 use, Solidity is the most drained frontend in the
tree.

It is also the only one that is **not byte-identical**.

### 18.4 The A/B gate fails 13/13 on Solidity

§11.4 names the `--goto-functions-only` A/B against `--no-irep2-native-body` as
the gate that "earned its place", and warns that byte-identity is strictly
stronger than verdict parity. That gate has evidently never been run against
this frontend. It fails on **every Solidity test sampled** — 13/13 in one
stride sample, and 8/8 re-run on a clean (uninstrumented) binary — at 24 to
148 divergent lines per test, after normalising the two known noise sources
(the GOTO timing lines and the per-run `/tmp/esbmc*` path).

The controls are clean, so this is Solidity-shaped, not a normalisation
artefact: **C 10/10 identical, Python 5/5, Jimple 15/15**, same sweep, same
binary.

Every divergent instruction is a **RETURN**:

```
native:   // 2902 no location        legacy:   // 2902
          RETURN: 1                            RETURN: 1
```

The native arm assigns the statement's own IREP2 location
(`goto_convert_functions.cpp:646-654`, `r->location = ret.location`). Where
that location is nil, the instruction is nil-located; the round-trip's
`convert_return` reads the location off the migrated `codet`, which is
empty-but-present. Both are "unlocated" to a reader, but `is_nil()`
distinguishes them, and the dispatcher's contract is byte-identity, not
approximate agreement.

Two things make this worth fixing rather than waiving:

1. It is **on master today**, on the default path — the native dispatcher is
   on unless `--no-irep2-native-body` is passed.
2. The return arm is the one arm that does *not* route its location through
   `effective_location` (contrast lines 278, 336, 429, 453), which is why it
   is the only shape that diverges.

Jimple is byte-identical 15/15, but trivially so: a decline falls back to the
round-trip, and the round-trip is the reference. Solidity is the only frontend
that takes the native path everywhere and disagrees with it.

### 18.5 What this does to the Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc-cpp` | drained; residue = assert-fold | gated per patch (§11.4) |
| `esbmc` (C) | 4 / 60 tests | gated per patch |
| `python` | dominant site fixed by #6695 (merged) | not swept |
| `esbmc-solidity` | **0 / 26** | **fails 13/13** |
| `jimple` | 24 / 15 tests, one genuine site | **15/15** |

The measurement-access blocker §15.4 recorded is **gone**; all five suites are
measurable here. What replaces it is sharper: *"0 fallbacks corpus-wide" is not
the exit criterion it was taken to be.* A frontend can reach zero declines and
still not reproduce the round-trip. The criterion needs both clauses, and the
A/B sweep needs to run per frontend, not per patch — a patch developed against
`esbmc-cpp` is gated against `esbmc-cpp`, and Solidity is what that misses.

### 18.6 Reproduction

Both numbers come from temporary instrumentation — one `fprintf` at each of
`convert_native_rec`'s 21 `return false` sites, printing `get_expr_id(code2)`,
which is exactly the site name §12/§13/§17's tables use. There is no census
switch in the tree; §11.4's "census env var" describes a build that was never
merged. The byte-identity sweep needs no instrumentation at all — it is the
A/B, normalised. Normalise `esbmc*` broadly: the C driver's temp dir is
`esbmc.<hash>` and Solidity's is `esbmc_solidity_temp-<hash>`, and a pattern
that catches one and not the other reports a false divergence. Match the name
wherever it appears, not only after a `/` — see §7 rule 1 and §20.3.

## 19. §18.4's defect fixed, and what the whole-suite sweep found underneath (2026-08-05)

§18.4 sampled 13 Solidity tests. Sweeping all 520 changes both the fix and the
picture of what is left.

### 19.1 The RETURN divergence was two defects, not one

The nil-location diagnosis holds, and the fix is the one §18.4 implies: route
the RETURN and its end-of-function GOTO through a materialised-empty location
rather than the nil `location2t`, because `convert_return` reads its location
off the round-tripped `codet` through the **non-const** `exprt::location()`,
which materialises an empty — and so not nil — `#location`. The native decl arm
already open-coded that step; both now share one helper.

Fixing it exposed a second: `convert_return`'s `else` arm logs *"function
should not return value"*, and the native arm had no counterpart, so the
diagnostic was silently dropped. §18.4 could not see this — C and C++ reject
the shape, and on Solidity the RETURN divergence masked it. The native arm now
delegates that shape, as it already does for the four `convert_return`
rewrites.

### 19.2 Whole-suite result: 502 / 510

| | before | after |
|---|---|---|
| `esbmc-solidity` A/B | fails every test sampled (13/13) | **502 identical, 8 divergent** (10 tests skip: no source file) |
| controls | C 10/10, Python 5/5, Jimple 15/15 | C 80/80, Python 25/25, Jimple 15/15, `esbmc-cpp/destructors` 14/14 |

### 19.3 The eight residuals are a different defect — and it is not stable

Every residual is **location-only**: zero instruction-text differences across
all eight. The divergent locations are synthetic, always one line past the end
of the contract (`swc_107_1`: 57-line file, native 59 vs legacy 58;
`doftcoin_1`: 104 lines, native 105 vs legacy 106 — note the direction
reverses), and they land on the generated scope-exit run — `DEAD`,
`END_FUNCTION`, and whatever else inherits from it.

The sharper finding is that **the legacy path is not run-to-run
deterministic**. Ten repeats of `erc20_1` on the *same* binary, *same* flags,
`--no-irep2-native-body` throughout, produce two distinct outputs — 8 runs at
`line 96`, 2 at `line 97`. That is why the divergent set moves between sweeps:
`erc20_1`, `swc_107_1` and `whole_contract_1` appeared in one sweep and not the
next, and re-running them 5×5 shows native and legacy agreeing. Only the eight
above diverge stably.

Two consequences:

1. **A single A/B run is not a verdict** on a Solidity test. Re-run a
   divergence before believing it; §18.4's 13/13 was safe only because the
   RETURN defect was universal and large.
2. A nondeterministic synthetic location is a defect in its own right,
   independent of the dispatcher — it is reachable with the native path off.

Neither is fixed here; they are filed as #6759 (the stable divergence) and
#6760 (the nondeterminism). Both predate the dispatcher: the fix in §19.1 can
only turn a nil location into a blank one, so it cannot produce a line-number
difference, and it cannot introduce nondeterminism.

### 19.4 Reproduction

Same A/B as §18.6, no instrumentation. For the residuals, run each side five
times and compare the *sets* of output hashes, not one run against one run —
`native_variants`, `legacy_variants`, and whether the two sets intersect is the
measurement that separates a stable divergence from a nondeterministic one.

## 20. §18.2's Jimple site closed — and what its mutants say about the gates (2026-08-05)

§18.2 recorded Jimple's one genuine decline site: a **bare**
`code_cpp_throw2t` *statement*, 12 declines across the 15-test suite, which no
dispatcher arm claimed and which therefore took each containing function into
a whole-function fallback. It is fixed by the same statement-local delegation
the eight merged patches use.

### 20.1 Result

| | declines | jimple suite | A/B byte-identity |
|---|---:|---|---|
| before | **12** (12 of 15 tests, 1 each) | 15/15 pass | 15/15 identical, but *trivially* — §18.4 |
| after | **0** | 17/17 pass | **15/15 identical, non-trivially** |

The A/B number is unchanged and that is the point: before the fix those twelve
functions were converted by the round-trip, so the native arm was compared
against itself. They now take the native path end-to-end and still agree
byte-for-byte. Jimple is the first frontend to reach **both** clauses of the
criterion §18.5 says the exit needs — zero declines *and* byte-identity.

The delegation needs no `tmp_symbol`/`context`/`targets` snapshot: like #6668,
#6672, #6674, #6677 and #6678 it runs *before* any native attempt on the
statement, so §11.3's two bounds do not apply.

The two tests added here do **not** execute the new arm — they pass
`--no-irep2-native-body`, which short-circuits `try_convert_body_native`
before the dispatcher is entered. They are the *legacy half* of an A/B pair
whose native half already exists (`github_4715_irep2_bodies_jimple_01{,_fail}`
carry byte-identical inputs on the default path), so what they make durable is
native/legacy verdict agreement on a throw-bearing body. Coverage of the arm
itself comes from the twelve pre-existing tests, measured by the census, not
from anything this patch adds.

### 20.2 The mutants, and which gate caught which

Three mutants were run rather than assumed, because §11.4 and §14.2 both turn
on the difference between a gate passing and a gate discriminating:

| mutant | what it breaks | caught by |
|---|---|---|
| M1 — arm absent (`return false`) | nothing observable; falls back | **only the decline census** |
| M2 — arm present, conversion dropped | the throw disappears | **6 regression tests** + A/B 12/15 |
| M3 — `restore_value_locations` given a nil stamp | nothing observable | **nothing** |

M1 is the honest limit of this patch class: the delegation is
behaviour-preserving by construction, so *no verdict test can distinguish an
arm that exists from one that does not.* Only the census can. Do not ask a
`test.desc` to pin arm presence; ask it to pin arm correctness, which M2 shows
it does.

Read M2's kill list off ctest's full output, not its tail: the first run of
this table said five, because `tail -8` cut the head of the failure list. The
sixth is `github_4715_irep2_bodies_jimple_01_fail`, whose input is
byte-identical to `kt-hello-false` and whose `--irep2-bodies` flag is a
documented no-op, so it takes the native path like the other five. Six of the
twelve throw-bearing tests expect FAILED, and all six flip.

M3 is a live coverage note rather than dead code. `restore_value_locations`
iterates operands, and Jimple's throw has none — `jimple_statement.cpp:368`
builds `codet("cpp-throw")` with the thrown value deliberately unattached
(a frontend TODO). The call is required for byte-identity the moment a value
*is* attached, and the C++ expression-statement arm relies on it today, so it
stays; it is simply unexercised by any corpus that currently reaches this arm.

### 20.3 A normalisation gap the C control exposed

The C control sweep reported one divergence, `gcc_nested_func_06`, which was
neither: `--gcc-nested-functions` synthesises a per-run temp **file name**,
`esbmc-nested.<hash>.c`, which appears *without a leading slash* inside a
symbol id (`c:esbmc-nested.4b6b-67a7.c@F@...`). §18.6's pattern anchors on
`/esbmc*` and misses it.

The control settled it, exactly as §7 rule 7 prescribes: the legacy arm run
against **itself** three times produced three distinct hashes. Widen the
pattern to `s@esbmc[-._][A-Za-z0-9._-]*@TMPD@g` — no leading slash — and the
test is identical on both arms. C is then **138/138** on a stride-12 sample.

This is the same class as §19.3's Solidity finding, arrived at from the other
direction: there a synthetic *location* varied run to run, here a synthetic
*file name* does. Treat any per-run artefact as noise until a self-control
says otherwise.

### 20.4 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc-cpp` | drained; residue = assert-fold | gated per patch (§11.4) |
| `esbmc` (C) | 4 / 60 tests | **138/138** (stride-12, §20.3 normalisation) |
| `python` | dominant site fixed by #6695 (merged) | not swept |
| `esbmc-solidity` | 0 / 26 | 502/510; 8 residuals = #6759, #6760 |
| `jimple` | **0 / 15** | **15/15** |

What is left before the round-trip can be deleted is now short and named: the
assert-fold in C/C++/Python, a Python A/B sweep that has never been run, and
Solidity's eight residuals — which #6759 and #6760 already establish are *not*
dispatcher defects.

## 21. The Python A/B sweep, run — and the one defect it found (2026-08-08)

§20.4 listed the Python sweep as the one clause never measured. It is run here,
at stride 15 over `regression/python` (303 of 4 539 tests), same A/B as §18.6.

### 21.1 Result

| | divergent | identical |
|---|---:|---:|
| before | **19** / 303 | 284 |
| after | **0** | **303 / 303** |
| controls (C stride-12, C++ stride-12) | 1 / 202, pre-existing (§21.4) | 201 |

A further 16 tests diverged only under §18.6's normalisation and are not
counted above; §21.3 records what they needed.

### 21.2 One defect, and it is a hole in a stated premise

All 19 are the same site, and they are location-only. The native `ASSIGN` arm
stores `code2` verbatim on the reasoning — written into the code as a comment —
that "migrate_expr drops the operand locations, so none of
restore_value_locations' stamping survives in the stored code." That premise is
false for exactly one kind: `if2t` carries a location field
(`irep2_expr.h:786`) and `migrate.cpp:1006` round-trips it. So a ternary nested
in a side-effect-free right-hand side keeps its stamped location on the legacy
path and loses it natively.

Python is where it shows because Python is where the shape occurs: floor
division lowers to an arithmetic expression with an unlocated `if2t` correction
term, so every `//` inside an assignment hits it. C and C++ do not — the clang
frontends stamp sub-expression locations at parse time, so the ternary already
has one and the legacy stamping is a no-op.

The fix is the IREP2 half of `restore_value_locations`: stamp the statement's
effective location onto location-less `if2t` operands before storing `code2`.

**The premise is written into four arms, not one.** The A/B sample only reached
the `ASSIGN` one; review found the same sentence — and the same divergence —
at the three other sites that store `code2` verbatim, each reproduced against
the patched binary before being fixed:

| arm | Python shape that reaches it |
|---|---|
| `code_assign2t` → ASSIGN | `y = (x + n // x) // 2` |
| `code_return2t` → RETURN | `return (x + n // x) // 2` |
| `code_expression2t` → OTHER | `(x + n // x) // 2` as a bare statement |
| `code_function_call2t` → FUNCTION_CALL | `g((x + n // x) // 2)` |

`code_decl2t` was probed and does not diverge: a decl with an initializer
delegates on `has_sideeffect` before reaching a verbatim store. Each of the four
arms has already excluded code-typed operands by the time it emits, so unlike
`restore_value_locations` the IREP2 walk never has to re-root on a nested
statement — an invariant the helper's comment now states, because it is a
coupling across a function boundary rather than a local property.

### 21.3 The sweep needed three normalisations §18.6 does not name

Each was settled by the §7 rule 7 self-control — the legacy arm against itself —
not by inspection:

| artefact | why it varies | normalisation |
|---|---|---|
| `GOTO program processing time: N.NNNs` | wall clock | `time: Ts` |
| `ESBMC_unpack_temp_<n>` | temp name derived from an address | `_N` |
| `ASSIGN __file__={ 47, 118, ... }` | the astgen temp dir, **as decimal character codes** | collapse the initialiser |

The third is the one to remember: `__file__` holds the per-run temp directory
encoded byte-by-byte, so no amount of widening §20.3's `esbmc[-._]…` text
pattern can reach it. A per-run artefact need not be legible as text.

### 21.4 Two findings the sweep produced that this patch does not fix

1. **A C divergence that is not location-only.** `esbmc/cwe_uninit_array_vla`
   (`--uninitialised-vars-check --incremental-bmc`) renders a VLA bound as `n`
   natively and `tmp$1` under the round-trip — the first *instruction-text*
   divergence recorded in any suite; every prior residue was a location. It
   reproduces with the patch reverted, so it predates it. Not filed yet.
2. **The A/B sees `if2t::location` only through the tree-dump fallback.** The
   dump renders a `#location` block only where `from_expr` cannot print the
   expression; on a printable one the field is invisible. Python surfaced this
   defect only because its `xor` node forces the fallback, which is also why the
   303-test sample reached one of the four affected arms and not the other
   three. Treat the sweep's coverage of this field as partial.

### 21.5 Mutants

| mutant | what it breaks | caught by |
|---|---|---|
| M1 — stamping call removed | the ternary's location | `…ternary_loc_01` (ASSIGN) and `…_03` (RETURN/OTHER/CALL); and the A/B, 19/303 |
| M2 — stamp unconditionally, overwriting a frontend `?:` position | a C/C++ ternary's own location | **nothing** — §21.4 item 2 is why |

M1 was run, not assumed: reverting the call fails exactly the two tests that pin
the arms and leaves `…_02` — the legacy-path control, which passes pre-patch by
construction — green.

M2 is the honest limit. The guard is kept on the semantics rather than on a
gate: `irep2_expr.h:787` says the field carries the `?` position for witness
branching, so a frontend that supplied one must win. Do not read the passing
gates as evidence the guard is exercised.

### 21.6 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc-cpp` | drained; residue = assert-fold | gated per patch (§11.4) |
| `esbmc` (C) | 4 / 60 tests | 138/138 (stride-12, §20.3); 1 divergence at stride-12 here, §21.4 |
| `python` | dominant site fixed by #6695 (merged) | **303/303** (stride-15) |
| `esbmc-solidity` | 0 / 26 | 502/510; 8 residuals = #6759, #6760 |
| `jimple` | 0 / 15 | 15/15 |

Python's 303/303 is a sampling result, not a proof — §21.2 is the standing
warning that a shape absent from the sample can still carry the defect, and
§21.4 item 2 bounds what the dump can observe at all. What is left is the
assert-fold in C/C++/Python, Solidity's eight residuals, and the C divergence in
§21.4 — which, unlike the Solidity eight, has not been shown to predate the
dispatcher series as a whole, only this patch.

> **Provenance.** §21.7 and §21.8 arrived from the parallel Python sweep merged
> as #6829, which sampled at stride 12 (379 tests, 24 divergences) where §21.1
> above sampled at stride 15 (303 tests, 19 divergences). Both measured the same
> defect — the location-less `if2t` of §21.2 — so their analysis carries over
> unchanged, but where they cite §21.1's or §21.6's figures they mean that
> sweep's, not this one's.

### 21.7 The obvious fix for §21.2 is refuted

Recorded in §14's spirit, because the candidate is the one anybody looking at
§21.2 will reach for first, and it is wrong in a way the A/B metric actively
hides.

`handle_floor_division` (`python_math.cpp`) builds the correction ternary with
`python_expr::build_if(cond, gen_one(div_type), gen_zero(div_type))` and sets no
location, while the float path three lines up does
`floor_call.location() = bin_expr.location()`. The obvious patch is to make the
integer path match:

```c++
if_expr.location() = bin_expr.location();
```

It works, by the metric. All 24 divergent tests plus `github_4792` go to
byte-identical — 25/25.

**It is still wrong.** Measure the *legacy* arm before and after, which the A/B
alone never does:

| | line | column |
|---|---:|---:|
| legacy, before the patch | 276 | 8 |
| legacy, after the patch | 265 | 10 |

`bin_expr.location()` is not the statement's location — 265 is up in the
function-header region, not the `y = (x + n // x) // 2` the instruction came
from. Pre-setting a location in the converter makes `restore_value_locations` a
no-op on that node, because it only fills nodes that are location-*less*
(`goto_convert_functions.cpp`). So the patch does not pull native up to legacy;
it pulls **both arms down** onto a worse location, and byte-identity improves
because fidelity got uniformly worse on both sides.

Two things follow, and the second is the more general one:

1. The real fix is on the native side, not in the converter: an IREP2-level
   equivalent of `stamp_value_locations` that fills a nil `if2t::location` from
   the enclosing statement. That touches the shared dispatcher, so it wants its
   own gates and its own patch — it is deliberately not attempted here.
2. **Byte-identity is a comparison, not a correctness measure.** It cannot tell
   "native was fixed" from "legacy was broken to match". Any patch justified by
   a divergence count must also show the legacy arm unchanged; §18.4's A/B
   protocol does not require that today, and this is the case that shows it
   should.

### 21.8 The fix landed — and the sweep understated its reach by 3 sites

§21.7's "real fix is on the native side" is #6835. Two things about it are worth
recording here, because they are properties of *this sweep*, not of that patch.

**The divergence set named one emission site; four were affected.** The nil
`if2t::location` is not specific to the assignment handler. A nested ternary can
also travel through the native `return`, the bare-call and the
expression-statement emission points, and all three dropped the location the
same way. None of them appears in §21.1's divergent set — no test in the
stride-12 sample happened to put a floor division in a return or a call
argument, so the sweep reported those paths clean.

This is §20.2's M1 result reached from the other direction. There, no verdict
test could distinguish a delegation arm that exists from one that does not, and
only the census could. Here, no A/B sweep could distinguish an emission site
that stamps from one that does not *unless the corpus happens to route a ternary
through it* — and a 379-test sample routed one through exactly one of four. The
sites were found by probing each emission point directly with a constructed
input, after reading the handlers.

**So a divergence count is a lower bound on defect reach, never a measure of
it.** §21.1's "24 divergences, one site" was accurate about what diverged and
misleading about what was broken: the correct statement is *one site observed,
reach unmeasured*. Any future sweep row should be read that way, and a fix
derived from one should enumerate the code paths that share the cause rather
than the tests that happened to catch it.

The corresponding correction to §21.6: the `isqrt` operand location is no longer
"left to a separate patch" — it is #6835, covering all four sites, with A/B test
pairs whose native arms fail without it.

## 22. §21.4's C divergence is a soundness bug — and the second half of the same premise (2026-08-08)

§21.4 filed `esbmc/cwe_uninit_array_vla` as "the first instruction-text
divergence, not yet filed." Run down, it is not a cosmetic at all: on the
default (native) path ESBMC **silently accepts a real out-of-bounds read**.

### 22.1 The reproducer

```c
int main(void)
{
  int n = 1;
  int a[n];
  a[0] = 42;
  n = 100;
  return a[5];        /* ASan: dynamic-stack-buffer-overflow */
}
```

| path | bound check emitted | verdict |
|---|---|---|
| `--no-irep2-native-body` | `5 < (signed long int)tmp$1` | **FAILED** (correct) |
| default (native) | `5 < (signed long int)n` | **SUCCESSFUL** (misses it) |

`n = 100` is what turns the stale bound into a *vacuous* one, so the missed bug
needs a reassignment; without it the two bounds are equal and the divergence is
invisible in the verdict — which is why the original test
(`cwe_uninit_array_vla`, no reassignment) passed on both paths and the defect sat
in the A/B as a text difference only.

### 22.2 Root cause: the *other* thing migrate_expr normalises

C11 6.7.6.2p5 evaluates a VLA's size expression once, at the declaration, so
`convert_decl` snapshots it into a temporary and **retypes the array symbol
mid-body** — `s->set_type(...)`, `goto_convert.cpp`. The legacy path picks that
up for free, and not by mutating its tree: `sym_name_to_symbol`
(`migrate.cpp:613`) deliberately re-reads **every level0 symbol's type from the
global symbol table** rather than trusting the expression's own, with its own
comment explaining why ("various things out there get parsed in with a partial
type"). So a statement converted *after* the retype migrates with the new type.

A native arm storing `code2` verbatim never re-migrates, so it keeps the
frontend-time `int[n]`. `goto_check`'s bounds check then reads `array_size`
straight off that stale type (`goto_check.cpp`, `ns.follow(ind.source_value->type)`).

This is the same shape of defect as §21.2 and it was hiding behind it:
**`migrate_expr` performs two normalisations that a verbatim store skips** — the
ternary location, and the symbol-table type. §21 fixed the first at four arms;
this fixes the second at the same four, behind one `normalise_native_code`
helper whose contract is now stated positively: *`code2` as `migrate_expr` would
have produced it from the legacy statement the fallback converts.*

### 22.3 Result

| sweep (divergences) | before §21 | after §21 | after §22 |
|---|---:|---:|---:|
| `esbmc` (C) + `esbmc-cpp` stride-12 | 1 / 202 | 1 / 202 | **0 / 202** |
| `python` stride-15 | 19 / 303 | 0 / 303 | 0 / 303 |

The C sample is clean for the first time. That is *not* the exit criterion met:
§22.6 is a defect this sample cannot see, found by review rather than by
measurement, and it is the second time on this patch that the sweep's silence
was mistaken for coverage.

### 22.4 Mutants

| mutant | what it breaks | caught by |
|---|---|---|
| refresh disabled, stamping kept | the VLA retype | **both** new tests — `…vla_retype_01_fail` flips to SUCCESSFUL (false negative), `…_01` to FAILED (false positive) |
| stamping disabled, refresh kept | the ternary location | the §21.5 tests only |

The two normalisations are independently pinned, which matters because they
share a helper and a call site: neither test set can pass on the other's fix.

### 22.6 Review found the same bug at the condition guards

The statement arms were fixed first, because those are what the sweep reported.
Review then reproduced the identical missed out-of-bounds read with the access
in an `if`, `while`, `do`/`while` and `for` condition — those arms fold the
condition into a GOTO guard verbatim, so they share the premise and were not
covered. The sample contains no VLA in a branch condition, so no amount of
re-running it would have surfaced this.

All six sites (the four statement arms plus the four condition guards, and
`code_assert2t`/`code_assume2t`'s guards, which are Python-reachable) now go
through the one `normalise_native_code` chokepoint.

### 22.5 What this says about the A/B as a gate

§21.4 item 2 warned the sweep's *location* coverage was partial. This is the
sharper lesson and it runs the other way: the sweep **did** report this
divergence, plainly, in instruction text — and §21 read it as "location-only
residue, filed for later" because every prior residue had been. A text
divergence is not the same class as a location one, and the C suite had never
produced one before. **Re-classify before deferring**: an unexplained A/B
divergence is a defect of unknown severity, not a cosmetic, until it has been
run down. This one was a default-on missed bug that had shipped.

## 23. The assert-fold reproduced — the last named decline residue (2026-08-08)

§12.2 named the assert-fold as the residue both C and C++ carry, and §20.4/§22
carried it forward as one of the three things left before the round-trip can go.
`generate_ifthenelse` collapses a branch that reduces to a lone `assert(false)`
into the guard; the native arm detected those shapes and **`return false`d**,
which is a *whole-function* fallback — worse than the statement-local delegation
the rest of the dispatcher uses. It now reproduces the fold.

### 23.1 The shapes, and which are corpus-reachable

| shape | native handling | reached by |
|---|---|---|
| then-branch is a lone `assert(false)`, no else (or a no-op else) | folded, guard `!c` | `…assert_fold_01` |
| else-branch is a lone `assert(false)`, then-branch a no-op | folded, guard `c` | `…assert_fold_01` |
| both branches lone `assert(false)` | both folded | `…assert_fold_01` |
| then-branch is a lone `assert(false)`, else-branch a *no-op* | folded, guard `!c` | `…assert_fold_01` |
| `(void)((cond) \|\| (assert(0),0))` — the C-library idiom | folded, guard `!c`, second instruction dropped | **`regression/esbmc/github_1565`** and 3 others; `…assert_fold_03` |

and one shape that is not a fold but a delegation:

| a fold that fires and still leaves the other branch to convert | delegated (the legacy re-entry with branches swapped is not reproduced) | `…assert_fold_02` |

**Only the `||` idiom occurs in the corpus.** A stride-6 instrumented scan of
`regression/esbmc` + `regression/esbmc-cpp/cpp` (405 tests) fires the fold on
exactly four — `github_1565`, `no_pointer_check_4`,
`interval_can_handle_global`, `github_5998-long-chain_fail` — and every one is
`idiom=1`. The other shapes were reached only by written reproducers
(`__ESBMC_assert(0, …)` in branch position), which is what the new tests pin.
Every branch this patch adds is shown live by one or the other, per the C-Live
obligation; none is dead instrumentation.

**The idiom's gate was wrong on the first cut, and review caught it.** Legacy
gates that fold on the else *program* being observationally no-op
(`is_no_op_program`); the native arm tested the *AST* (`else_case` nil), so
`if (c) { assert(0); g = 1; } else { }` folded on one path and not the other.
Not corpus-reachable, but a byte-identity break, and the third time on this
branch that a first cut was scoped by what the sweep happened to sample rather
than by what the legacy code actually says. `…assert_fold_03` pins it. The
shared predicate is now `is_no_op_program` in `remove_no_op.h` — previously a
file-static in `goto_convert.cpp` that this arm had copied, which is how the two
came to disagree.

### 23.2 Mutants — and why one of them cannot be caught

| mutant | what it breaks | caught by |
|---|---|---|
| M1 — fold arms replaced by `delegate_to_legacy()` | nothing observable | **nothing** (see below) |
| M2 — folded guard `c` instead of `!c` | the assertion's condition | `…assert_fold_01` (text) and `…_01_fail` (verdict: the assume makes the sign observable), plus the A/B on `github_1565` |
| M3 — idiom gated on an AST-empty else | the no-op-else idiom | `…assert_fold_03` |

M1 is §20.2's limit again, and it is worth restating because it is the reason
this residue survived so long: **a behaviour-preserving delegation is
indistinguishable from the arm that replaces it by any verdict or output test.**
The old code's `return false` and the new fold produce byte-identical programs.
Only a decline census can tell them apart, which is why §23.1 reports the scan
rather than resting on the green suite.

### 23.3 A/B and a harness correction

C stride-12 + C++ stride-4: **327/328**. A wider C++ stride-4 sample (189
tests) reports one divergence, `cpp_stack_top_bug`, which the §7 rule 7
self-control immediately disqualifies: it runs `--k-induction-parallel`, and the
legacy arm against **itself** produces two different hashes on consecutive runs.
The diff is interleaved whitespace from the forked workers. *Exclude
`--k-induction-parallel` tests from the A/B* — this is the third distinct
per-run artefact class the sweep has hit (§19.3 a synthetic location, §20.3 a
synthetic file name, §21.3 a temp dir encoded as character codes), and the
self-control caught all three.

### 23.4 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc-cpp` | assert-fold now folded; residue = `--error-label` only | 327/328 with C (the 1 is §23.3 harness noise) |
| `esbmc` (C) | assert-fold now folded; residue = `--error-label` only | as above |
| `python` | dominant site fixed by #6695 (merged) | 303/303 (stride-15) |
| `esbmc-solidity` | 0 / 26 | 502/510; 8 residuals = #6759, #6760 |
| `jimple` | 0 / 15 | 15/15 |

What is left is `--error-label` (§12.2: `convert_label` turns a matching label
into an `ASSERT(false)` carrying property metadata; invisible to any census that
does not replay `test.desc` flags) and Solidity's eight residuals. The
assert-fold row of §12.3, carried since 2026-08-04, is closed.

## 24. `--error-label` reproduced — the decline residue is now empty (2026-08-08)

§12.2 named two genuine decline sites and called both "candidates for the same
statement-local delegation." §23 closed the assert-fold; this closes the other,
and it is the last one either census found.

`convert_label` turns a label matching `--error-label` into an `ASSERT(false)`
carrying `property`/`comment`/`user_provided` metadata, and makes **that
assertion** the label's target so a `goto` lands on it. The native label arm
detected the shape and `return false`d. It now reproduces it.

### 24.1 Why it outlived the rest

§12.2 already said it: the site fires only under a flag, so it is invisible to
any census that does not replay each test's `test.desc` flags. Both the C++
census (§11) and the whole-suite sweeps developed patches against default flags,
and the arm never appeared. It is the one residue that a *better sample* would
never have found — only reading the legacy function does.

There is a second reason to be careful here, recorded in
`docs/agents/subagents/esbmc-verifier.md` ("Reachability checks"):
ESBMC reports `VERIFICATION SUCCESSFUL` **silently** when the label is absent
from the GOTO program, which is indistinguishable from "label unreachable." That
shows up in the mutant table below.

### 24.2 Mutants

| mutant | what it breaks | caught by |
|---|---|---|
| M1 — arm removed (`return false`) | nothing observable | **nothing** — §23.2's limit again |
| M2 — assertion guard `true` | the error label stops failing | `regression/cbmc/01_cbmc_error-label1` (verdict) **and** the A/B on it |
| M3 — `comment("error label")` dropped | the claim's rendered text | **only** the new `…error_label_01_fail` |
| M4 — `user_provided(true)` dropped | `--no-assertions` stops skipping the claim | **only** the new `…error_label_02` |
| — `property("error label")` dropped | *nothing* | nothing, and nothing can |

The metadata splits three ways and only review caught that: `--goto-functions-only`
renders `comment` but not `property` or `user_provided`, so one test cannot pin
all three. `property` is genuinely unobservable — every reader compares it
against other literals — so the call is kept for fidelity and **is not claimed
to be tested**. `user_provided` needed a second test, because none of the 162
`--error-label`-bearing tests pairs the flag with `--no-assertions`.

M2's A/B also shows the arm is genuinely exercised, which is the reachability
evidence M1 cannot supply. Worth recording from the same run: under M2 the A/B
diverges on `01_cbmc_error-label1` but **not** on `esbmc-unix/github_2513_1`,
because that test's label is not the one it names — the
silent-SUCCESSFUL trap above, visible here as a test that cannot discriminate
anything
about this arm.

Worth noting from the same run: under M2 the A/B diverges on
`01_cbmc_error-label1` but **not** on `esbmc-unix/github_2513_1`, because that
test's label is not the one it names — the silent-SUCCESSFUL trap above, visible
here as a test that cannot discriminate anything about this arm.

### 24.3 A/B

All 162 `--error-label`-bearing tests outside `regression/disabled`: **162/162**
byte-identical. (The first count reported here was 29 — a glob that missed the
nested suite directories, and with them the whole `esbmc-cpp/try_catch/nec_ex*`
cluster, which is the most interesting set because it combines the error label
with the `cpp_catch` legacy delegation.)

### 24.4 A test this patch invalidated

`github_4715_irep2_native_body_goto_rollback_01` existed to pin
`convert_function`'s `targets` rollback, and its stated premise was *"`--error-label`
makes the label handler decline … which is exactly the ordering that leaves the
dangling entry behind."* That premise is now false, so its comment is corrected
rather than left to rot.

Chasing it produced a finding worth keeping: **the rollback is not discriminated
by any test, and was not before this patch either.** Removing
`targets = targets_before` leaves the whole suite green, because the failure mode
is a *dangling iterator read* in `finish_gotos` — latent UB, not a crash, and
not observable without a sanitizer build. Re-pointing the test at another
declining shape would not have fixed that; four candidate decliners were tried
under the mutant and none faulted. Pinning it needs an ASan build, which this
branch does not have.

### 24.5 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc-cpp` | **drained** | 327/328 with C (the 1 is §23.3 harness noise) |
| `esbmc` (C) | **drained** | as above; plus 162/162 on the `--error-label` set |
| `python` | dominant site fixed by #6695 (merged) | 303/303 (stride-15) |
| `esbmc-solidity` | 0 / 26 | 502/510; 8 residuals = #6759, #6760 |
| `jimple` | 0 / 15 | 15/15 |

Every decline site either census named is now closed. What remains before the
round-trip can be deleted is **Solidity's eight residuals** (#6759, #6760 —
already established as *not* dispatcher defects) and, more honestly, the
standing caveat of §21.4/§22.6: these censuses sample, and both defects fixed on
this branch were found by reading the legacy code, not by re-running a sweep.
"0 declines" is a statement about the corpus, not a proof about the dispatcher.

## 25. The decline census, finally run properly — and it is zero (2026-08-08)

§24.5 ended on a caveat: *"'0 declines' is a statement about the corpus, not a
proof about the dispatcher"*, and every census before this one was per-suite,
sampled, and — except §12's — run without replaying `test.desc` flags. This runs
the measurement that Phase 1's exit criterion actually asks for.

### 25.1 Method

Every `return false` inside `convert_native_rec` instrumented with one
`fprintf` printing its site index and `get_expr_id(code2)` — the same technique
§18.6 describes, but over **all 18 sites at once** (17 genuine plus the
`code_block` cascade) rather than the 21 of the original C++ census, and across
four frontends in one sweep. Stride-9 over
`regression/esbmc`, `regression/esbmc-cpp/cpp`, `regression/python` and
`regression/jimple`: **778 tests**, each replayed with its own `test.desc`
flags, `KNOWNBUG`/`FUTURE`/`THOROUGH` skipped. Solidity is excluded — it does
not run on this machine (§15.1's `solc` blocker, still live).

### 25.2 Result: one site, then none

| | tests declining | sites firing |
|---|---:|---|
| before | **49 / 778** | `code_assert` — side-effecting guard (+ `code_block` cascade) |
| after the assert delegation | **1 / 778** | `code_assume` — same shape |
| after the assume delegation | **0 / 778** | — |

Both are the same one-line story: `convert_assert`/`convert_assume` hand a
side-effecting guard to `remove_sideeffects`, which owns temp-symbol machinery
this dispatcher deliberately does not reproduce. The arm `return false`d, which
is a *whole-function* fallback; it now delegates the statement, exactly as the
throw/catch/return arms do. Byte-identical by construction, and measured:
**88/88** on every test the pre-fix census flagged.

In Python this is not a corner: a call in an assert guard is ordinary code, and
`assert double(x) == 6` was taking whole functions to the round-trip.

### 25.3 What the census does and does not establish

It establishes clause 1 of §18.5's two-clause criterion — **zero declines** —
on four frontends, with flags replayed, at a sample size no previous census
reached. Combined with §21-§24's byte-identity numbers (Python 303/303, C/C++
327/328, `--error-label` 162/162), both clauses now hold everywhere they can be
measured on this machine.

It does **not** establish that the dispatcher is complete. The honest bounds,
in order of how much they cost:

- **A decline census is blind to an arm that emits the *wrong thing*.** This is
  the load-bearing one, and review demonstrated it on this very patch: the
  assert and assume arms were the only two missing the `is_if2t` disjunct that
  every sibling carries, so a *side-effect-free* top-level ternary guard sailed
  past the new delegation and emitted `ASSERT c ? a : b` where legacy lowers to
  DECL/IF/GOTO under `--validate-violation-witness`. The census counts declines;
  that arm returns `true`. Reproduced and fixed here (§25.5).
- **The A/B ran on the wrong set to catch it.** 88/88 byte-identical, but those
  88 are exactly the tests that *previously declined* — the set where both paths
  are identical by construction. The statements that were always native have
  never been swept. A full-corpus A/B, and specifically one varying
  `--validate-violation-witness`, `--no-assertions` and `--condition-coverage`
  (the three options these arms branch on, and none of which appears in any
  `regression/python/*/test.desc`), is the missing measurement.
- **Solidity is unmeasured here**, and §18.3 is the standing warning that a
  frontend can reach zero declines and still not reproduce the round-trip.
- **Stride-9 is a sample.** The site this census found fired on 49 of 778 — hard
  to miss. A site firing on one test in ten thousand would not show up.
- **A green census cannot see an arm that should exist but does not.** §23.2's
  M1 again: delegation is behaviour-preserving, so nothing distinguishes
  "delegated" from "declined" except the census itself.

### 25.5 Two defects the census could not have found

Both came out of review of this patch, and neither is a decline:

1. **The missing `is_if2t` disjunct** described above, on the assert and assume
   arms. Fixed here; `…assert_ternary` pins it.
2. **`--no-assertions` aborted ESBMC on the native path** — `assert` under that
   flag is the one native kind that emits *nothing*, and the if-arm guarded its
   then-branch against an empty program but not its else-branch, so
   `y = tmp_y.instructions.begin()` handed `end()` to `make_goto` and
   `compute_target_numbers` asserted. Reproduces on `master` with a one-line
   Python file, so it predates this branch — but delegating side-effecting
   asserts keeps more functions on the native path under that flag, which
   widens the blast radius. Fixed here rather than left, with the guard made
   symmetric.

Neither shows up as a decline; neither shows up in any suite, because **no
`regression/python` test passes `--no-assertions`** and none passes
`--validate-violation-witness`. That gap is worth closing on its own.

### 25.6 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc` (C) | **0** (stride-9, flags replayed) | 327/328 with C++; 162/162 on `--error-label` |
| `esbmc-cpp` | **0** (same census) | as above |
| `python` | **0** (same census) | 303/303 (stride-15) |
| `jimple` | **0** (same census) | 15/15 (§20) |
| `esbmc-solidity` | not measurable here | 502/510; 8 residuals = #6759, #6760 |

Clause 1 is met on every frontend measurable here. Clause 2 is **not** fully
measured: the byte-identity numbers cover previously-declining tests, per-patch
gates, and per-suite samples — §25.3's second bound says what is missing. The next step is not another census — it is Solidity on CI, and then
the question Phase 1 exists to answer: whether `goto_convert_rec` and the
round-trip can be deleted, which needs the fallback to be provably unreachable
rather than merely unexercised.

## 26. The option-varied A/B — §25.3's missing measurement, and what it found (2026-08-08)

§25.3 named the gap: every byte-identity sweep so far ran on **default flags**,
and the three options these arms branch on —
`--validate-violation-witness`, `--no-assertions`, `--condition-coverage` —
appear in **no** `regression/python` `test.desc` at all. This runs the A/B under
each of them.

### 26.1 Result

Stride-17 over `regression/esbmc`, `regression/esbmc-cpp/cpp` and
`regression/python` (411 dirs, 384 comparable), each replayed with its own
`test.desc` flags plus the option under test:

| option set | before | after |
|---|---:|---:|
| default | 384/384 | 384/384 |
| `--no-assertions` | 384/384 | 384/384 |
| `--condition-coverage` | 384/384 | 384/384 |
| **`--validate-violation-witness`** | **140/384 — 244 divergent** | **384/384** |

244 of 384. The default-flag sweeps that have gated every patch in this series
could not see any of it.

### 26.2 One cause, and it is the §25.5 defect again

The native call arms — the `code_assign2t` call-rhs branch and the standalone
`code_function_call2t` arm — gate their arguments on `has_sideeffect` alone,
with a comment asserting that `do_function_call`'s own `remove_sideeffects`
calls are therefore *"no-ops we can skip issuing."* Under
`--validate-violation-witness` that is false for exactly the same reason it was
false for the assert and assume arms: `remove_sideeffects` is entered for a
top-level ternary regardless of side effects, and lowers it to DECL/IF/GOTO so
the `?` column reaches the branching waypoint. The operands the arms hand it
were never stamped, so every instruction of that lowering came out **unlocated**
— 1833 unlocated instructions natively against 1641 under the round-trip on a
single test.

The fix is one disjunct, `|| is_ternary(...)` (a nil-safe `is_if2t`, §26.4), on
the callee and each argument. Review then enumerated the rest, and the tally is
the finding worth keeping: **an arm needs the disjunct exactly when its legacy
counterpart calls `remove_sideeffects` unconditionally**, and by that test seven
arms carried it and seven did not —

| carried it | did not (fixed here) | correctly exempt |
|---|---|---|
| assign lhs, assign rhs, expression, decl init, return, assert, assume | call callee, assign call args, standalone call args, `if` cond, `do`/`while` cond, `for` cond, `switch` value | `while` cond — `generate_conditional_branch` gates on `has_side_effect` itself |

The four control-flow arms were invisible to the sweep for an incidental reason:
the C frontend wraps a control-flow condition in a `(_Bool)` typecast, so
`expr.id()` is `"typecast"`, not `"if"`. The shape only surfaces where the
ternary is already bool-typed (C++, Python) or in a `switch` value (any
language). That is a property of the frontend, not of the arms — and it is the
sharpest illustration yet of why an enumeration beats a sample: the sweep was
384/384 with four arms still wrong.

### 26.3 A fourth per-run artefact

The `--no-assertions` sweep reported one divergence,
`python/github_4792_fail`, which the §7 rule 7 self-control disqualified: two
runs of the legacy arm against itself gave two hashes. The varying token is
`unpack_<address>_0`, an operational-model temp named from a pointer — distinct
from §21.3's `ESBMC_unpack_temp_<n>`, which the normaliser already covered, and
distinct again from §19.3's synthetic location, §20.3's synthetic file name and
§21.3's character-coded temp dir. Four classes now, all found by the
self-control and none by inspection. **Run the self-control first, always.**

### 26.4 The fix segfaulted before it worked

`is_if2t(e)` is `e->expr_id == expr2t::if_id` — `operator->` on an **empty**
`expr2tc` dereferences null. The callee slot of a `sideeffect2t` function call
is nil for some shapes, so the first cut of this fix crashed ESBMC on 19 C tests
and 3 C++ ones (`github_170`, `align-deref_*`, `github_1220-*`, `github_2389_*`,
…). Every `is_*2t` predicate in the tree has this property, which is why the
codebase pairs them with `is_nil_expr` in most places; the guard is now a named
`is_ternary` helper so its six call sites cannot each forget it. (`is_symbol2t`
at the standalone-call arm's `f.function` is one place the pairing is *not*
made — reachable only for a void call with a nil callee, unobserved, and left
alone here rather than fixed blind.)

Three of those tests pin it: removing the guard segfaults them. The lesson is
narrower than "check for nil" — it is that **the suites caught this and the A/B
did not**, because a crash makes both arms fail and `ab_opt.sh` scores
`SKIP-ERR`. A sweep that skips on non-zero exit is blind to exactly the class of
bug that makes both paths exit non-zero. Run the suites, not only the sweep.

### 26.5 Phase 1 exit criterion

| suite | declines | byte-identical |
|---|---|---|
| `esbmc` (C) | 0 (§25) | 384/384 × 4 option sets, plus §21-§24's sweeps |
| `esbmc-cpp` | 0 (§25) | as above |
| `python` | 0 (§25) | as above |
| `jimple` | 0 (§25) | 15/15 (§20) |
| `esbmc-solidity` | not measurable here | 502/510; 8 residuals = #6759, #6760 |

384/384 × 4 option sets is a *sampling* result over three suites, plus
**161/161** over `regression/witnesses{,_validate}` — the suites that run
`--validate-violation-witness` natively, and the obvious place to have looked
first. It is not a proof, and §26.2 is the reason to say so plainly: the sweep
was already 384/384 while four arms were still wrong.

Outstanding, in order:

1. **Solidity**, which needs CI — §18.3's warning that zero declines does not
   imply reproduction still stands there, unmeasured.
2. **The option space is bigger than three.** Three were swept because three are
   what these arms branch on *today*. Any future arm that reads an option
   inherits the same obligation.

(Item 1 of the original list — a pre-existing `do`/`while` location bug — is
closed in §27.)

## 27. The `do`/`while` condition location — §26.5's open item, closed (2026-08-08)

§26.5 filed one defect rather than fixing it in passing: the native `do`/`while`
arm reported the *statement's* column where `convert_dowhile` reports the
condition's. It is closed here.

### 27.1 The mechanism, which is §21.2's again

`convert_dowhile` saves `code.op0().find_location()` **before** lowering, so the
loop-back branch is located at the condition. The native arm has no operand to
read — IREP2 values carry no location — so it substituted `here`, the statement
location, reasoning that `restore_value_locations` would have stamped exactly
that onto the operand.

That reasoning holds for every value kind but one. `stamp_value_locations` only
writes onto a node that *lacks* a location, and `if2t` is the single value kind
carrying its own through `migrate_expr` (irep2_expr.h:786) — the same fact §21.2
turned on. So a ternary condition arrives already located at the `?` column,
`find_location()` returns that, and the substitute was wrong:

```cpp
bool a, b, c;
int main() { do { a = true; } while (c ? a : b); return 0; }
```

| | loop-back branch |
|---|---|
| native, before | `line 16 column 12` → the `do` |
| round-trip | `line 16 column 12` → the `?` |

**On default flags** — no option needed. C hides it because the frontend wraps a
control-flow condition in a `(_Bool)` typecast, so the top node is not the
ternary; C++ and Python, whose ternaries are already bool-typed, do not.

`convert_dowhile` is the only legacy converter that calls `find_location()`, so
this arm is the only one with the substitute, and the fix is local: read the
ternary's own location when it has one, keep the existing nil-vs-empty fallback
otherwise.

### 27.2 Verification

`…dowhile_ternary_loc` pins the column and fails when the fix is reverted. The
`--validate-violation-witness` and default sweeps stay 384/384; C 1679/1682 and
C++ 752/755, pre-existing failures only.

### 27.3 What this closes, and what it says

It closes the last item this branch found and did not fix. Worth recording that
**three separate defects on this branch trace to one fact** — `if2t` is the only
value-level kind carrying a location — and each was found a different way: §21.2
by a sweep, §26.2 by an enumeration against the legacy source, §27 by review of
a patch fixing the other two. The fact is now cited at all three sites, which is
the cheapest available defence against a fourth.

## 28. Can the round-trip be deleted? Not yet — and the sample said otherwise (2026-08-08)

Phase 1 exists to answer one question: whether `goto_convert_rec` and the
whole-body round-trip can go. §25's census said **0 declines / 778 tests**, which
reads like yes. It is not, and the gap is the sampling caveat §25.3 wrote down
and this section collects on.

### 28.1 The full C/C++ corpus, not a stride

Same instrumentation, every `return false` in `convert_native_rec`, but over the
**entire** `esbmc`, `esbmc-cpp/cpp`, `esbmc-cpp11/14/17`, `cbmc`, `esbmc-unix`,
`floats`, `k-induction` and `jimple` corpus — **3 355 tests**, flags replayed.

| census | tests | declining |
|---|---:|---:|
| §25, stride-9 over four frontends | 778 | **0** |
| here, full C/C++ corpus | 3 355 | **1** |

One test: `regression/cbmc/01_cbmc_for4`. Stride-9 missed it because it is one
test in 3 355 — precisely the "one-in-ten-thousand would not show up" case
§25.3 named, arriving one section later than the warning.

### 28.2 The 15 sites, split

Reading them rather than sampling them, the sites divide cleanly:

**Cascade** (7) — fire only because a nested `convert_native_rec` returned
false, so they can never *originate* a decline: `code_block`, the `do`/`while`
body, the `for` init and iteration, the `switch` body, `switch_case`, `label`.

**Origin** (8) — a condition on the statement itself. Reachability, probed:

| site | condition | reachable? |
|---|---|---|
| `for` iteration (8) | sub-conversion left the destructor stack changed | **yes**, default flags — `for (i = 0; i < 3; acall(i++))` |
| `switch_case` (11) | sub-statement emitted nothing | **yes**, `--no-assertions` — `case 1: __ESBMC_assert(0, …);` |
| `label` (15) | sub-statement emitted nothing | **yes**, `--no-assertions` — `L: __ESBMC_assert(0, …);` |
| `code_expression` (2) | code operand that is not `cpp-throw` | not reached; try/catch/throw does not produce one |
| `code_expression` (3) | statement location nil or empty | not reached |
| `code_decl` (4) | symbol absent from the context | not reached |
| `for` condition (6) | `f.cond` nil | not reached — both C and C++ frontends synthesise a condition for `for(;;)` |
| `break` (12) / `continue` (13) | outside a loop or switch | not reached; ill-formed in C, so no frontend emits it |

"Not reached" is an honest negative from a constructed probe, not a proof: §21.2,
§26.2 and §27 were all found by reading rather than probing, and the same could
be true here. But five of the eight are defensive guards whose comments already
say so, and two (`break`/`continue` outside a loop) are ill-formed input.

### 28.3 The answer

**No.** Three origin sites are demonstrably reachable, and the fallback runs on
each. Two of the three need `--no-assertions` — the flag §25.5 recorded as
absent from every `regression/python` `test.desc`, and which has now produced a
crash (§26.4) and two live declines.

What deleting the round-trip actually requires, in order:

1. **The `for`-iteration site.** `remove_sideeffects` on an iteration statement
   containing a call with a side-effecting argument allocates a temp, whose
   `convert_decl` pushes a `code_dead`; the arm's destructor-stack invariance
   check then trips. `convert_for` handles that push; the native arm declines
   rather than assume it can. This is the only site reachable on default flags.
2. **The two "emitted nothing" sites**, which exist because `convert()` appends
   a SKIP where `convert_native_rec` may emit nothing — the same asymmetry that
   produced §26.4's crash. Fixing it at the source (make the native arms match
   `convert()`'s postamble) closes both at once and removes a whole hazard
   class rather than two symptoms.
3. **Solidity**, still unmeasured here.

Until then the fallback is load-bearing, and "0 declines" should be read as what
it is: a statement about a corpus, at a stride.

## 29. The three live sites closed — the fallback is no longer reachable from the corpus (2026-08-08)

§28 answered "can the round-trip be deleted?" with *no*, and named the three
reachable origin sites. All three are closed here, and the count that matters
moves from 1/3355 to **0/3355**.

### 29.1 The `for` iteration — the check was stricter than legacy

The arm declined when converting the iteration statement left
`targets.destructor_stack` larger than it found it. `convert_for` (goto_convert.cpp)
does no such thing: it converts the iteration, never touches the destructor
stack, and leaves any `code_dead` a declaration pushes for the **enclosing
block** to unwind — which is exactly what the arm's own comment already says
about the *init* leg three lines above. The check was symmetry with the body
leg, not a requirement.

`for (i = 0; i < 3; acall(i++))` leaks one such entry: `remove_sideeffects`
declares a temp for the side-effecting argument, and `convert_decl` pushes its
dead. Dropping the check admits it; the A/B is byte-identical on both the
reduced case and `cbmc/01_cbmc_for4` it came from.

The remaining failure legs now **delegate** rather than `return false`, matching
the body leg directly below them. That asymmetry — one leg of an arm taking a
whole-function fallback while the next takes a statement-local one — was worth
removing on its own.

### 29.2 The two "emitted nothing" sites — fixed at the source

§28.3 predicted these should be closed together, at the asymmetry rather than
the symptoms, and that is what happened. `convert()` ends with: *if the
accumulated program is still empty, add a SKIP at this statement's location*
(goto_convert.cpp). `convert_native_rec` had no counterpart, so the
`switch_case` and `label` arms — both of which need an instruction for their
target to sit on — declined when their sub-statement emitted nothing.

One helper, `ensure_nonempty`, reproduces that postamble, and both arms call it
where they previously bailed. `code_assert2t` under `--no-assertions` remains
the only native kind that can emit nothing, and a block already carries its own
SKIP, so the statement whose location is used is always one
`statement_location` knows.

### 29.3 Result

| census | tests | declining |
|---|---:|---:|
| §25, stride-9, four frontends | 778 | 0 |
| §28, full C/C++ corpus | 3 355 | 1 |
| here, full C/C++ corpus | 3 355 | **0** |

The origin-site count drops from 9 to 6 (§28.2's table put `break` and
`continue` on one row), and none of the 6 had been reached by any probe.
`return false` sites in `convert_native_rec`: **15 → 12**.

### 29.4 What this does and does not license

It does **not** license deleting the round-trip. What changed is the *evidence*:
before, one corpus input demonstrably needed the fallback; now none does. The
five remaining origin sites are unreached-by-probe, which §28.2 already flagged
as an honest negative rather than a proof — and this branch has produced three
defects found by reading rather than probing.

The gap between "no corpus input reaches it" and "no input can" is the whole of
what is left, and closing it is a different kind of work: a reachability
argument per site, of the kind the `esbmc-verifier` agent's Mode C
(`docs/agents/subagents/esbmc-verifier.md`) prescribes, not another
sweep. Two of the five (`break`/`continue` outside a loop) are ill-formed input
and should simply be asserted rather than handled; the other three are defensive
guards whose comments already say so.

Also still open, unchanged: **Solidity**, which needs CI.

### 29.5 A note on what these tests can pin

Both new tests are verdict tests, and neither discriminates the change — a
delegation and a decline produce byte-identical programs, so §23.2's M1 limit
applies to all three sites. The census is the instrument; the tests pin the
verdict under `--no-assertions` and on a side-effecting for-iteration, which
nothing else in the C suite did, and guard the shapes against a future change
that is *not* behaviour-preserving.

## 30. The Python corpus censused in full — and the lesson repeats (2026-08-08)

§28 censused the full C/C++ corpus because §25's stride-9 had missed a live
site. Python was left at stride-9. This runs it in full, and the outcome is the
same shape of result one rung down.

### 30.1 Result

| census | tests | declining |
|---|---:|---:|
| §25, stride-9 across four frontends | 778 | 0 |
| here, full `python` + `numpy` corpus | **5 305** | **5** |
| after the fix | 5 305 | **0** |

All five fire at one origin site: `code_expression2t` whose statement carries no
location. The arm needs one for the `OTHER` it emits, so it declined — a
*whole-function* fallback.

`regression/python/print1_expr_fail` reduces it to two lines:

```python
a = nondet_int()
print((a + 1) * 2)
```

`print(a)` and `print(1)` do not reach it; a **compound** argument does.

### 30.2 Why probing missed it

§28.2 marked this site "not reached" on a constructed probe, and §29.4 warned
that such a negative is not a proof. It took nine hours of that warning to cash
out: the site is reachable from ordinary Python, in five corpus tests, and
neither the stride-9 sample nor a hand-written probe found it. The probe failed
because I guessed at C shapes — an unlocated expression statement is a *Python
frontend* artefact, and nothing about the site's guard says so.

That is now the third time on this branch that the instrument found nothing and
the defect was real (§21.4's blind spot, §26.2's four arms, this). The pattern
is consistent enough to state as a rule: **a negative from a probe is worth
less than a negative from the full corpus, and both are worth less than a
reachability argument.**

### 30.3 The fix

Delegate, not reimplement. The arm hands the statement to `convert_expression`
exactly as the shapes above it do, which is byte-identical by construction and
keeps the surrounding statements native. Working out what location legacy
actually gives that `OTHER` — the arm's comment says "at an enclosing block" —
is a question the delegation makes moot, and guessing at it would have risked
the very byte-identity the delegation guarantees.

### 30.4 Where the fallback now stands

| corpus | tests | declining |
|---|---:|---:|
| C / C++ / Jimple (§29) | 3 355 | 0 |
| Python / numpy (here) | 5 305 | 0 |
| Solidity | — | not measurable here |

`return false` sites: **12 → 11**; origin sites **6 → 5**. Every site reachable
from either corpus is closed. The five that remain — an expression statement
with a non-`cpp-throw` code operand, a `code_decl2t` whose symbol is absent from
the context, a nil `for` condition, and `break`/`continue` with no target — are
unreached by 8 660 corpus tests and by probe, which after §30.2 should be read
as *evidence*, not proof.

## 31. Reachability arguments for the five remaining sites (2026-08-08)

§29.4 said the gap between "no corpus input reaches it" and "no input can" needs
a per-site argument rather than another sweep, and §30.2 said a probe's negative
is the weakest evidence available. Here are the arguments, from reading the
producers and the legacy counterparts rather than from probing.

### 31.1 Three sites where the legacy path aborts

| site | native guard | legacy counterpart |
|---|---|---|
| `code_break2t` | `!targets.break_set` | `convert_break`: `log_error("break without target"); abort();` |
| `code_continue2t` | `!targets.continue_set` | `convert_continue`: `log_error("continue without target"); abort();` |
| `code_decl2t` | symbol absent from context | `convert_decl`: `assert(s != nullptr);` |

This is the strongest class of argument available short of a formal proof, and
it does not depend on any corpus: **the fallback at these three sites cannot
change an outcome, because the path it falls back to terminates.** A run that
reaches any of them produces no verdict either way. They are not dead code in
the compiler's sense — they are unreachable *in any run that produces a result*.

The right end-state for all three is the legacy diagnostic, not a fallback: the
native arm should abort with the same message rather than route to a converter
that will. That is a deletion, so per the `esbmc-verifier` agent
(`docs/agents/subagents/esbmc-verifier.md`) it needs its own C-Dead proof
and its own PR; recorded here rather than done in passing.

### 31.2 The nil `for` condition has no producer

Every construction path for a `code_fort` sets `cond()`:

- `clang_c_convert.cpp` initialises `exprt cond = true_exprt();` and overwrites
  it only when the AST has one, so `for(;;)` gets `true` — which is why probing
  it found nothing, and this time the probe agrees with the reading.
- `clang_cpp_convert.cpp` takes the same shape.
- The two internal builders in `builtin_functions.cpp` (array initialisation and
  `cpp_new`'s element loop) both assign `loop.cond()` explicitly.
- Python desugars `for` into `while`, so it produces no `code_for2t` at all.

Unverified: Jimple and Solidity, whose loop lowering was not read. So the claim
is "no producer in the C/C++/Python path", not "no producer".

### 31.3 The expression-statement code operand is the one genuinely open site

`code_expression2t`'s operand becomes code-typed only through the round-trip's
own lowering of a nested `side_effect_exprt("cpp-throw")` to `codet("cpp-throw")`
— which the arm handles. What it declines is *any other* code statement in that
position, and nothing was found that produces one. But unlike §31.1 this rests
on a survey of producers rather than on legacy terminating, and unlike §31.2 the
guard is open-ended (`op.statement() != "cpp-throw"`) rather than a single
field. It is the site to attack first if the round-trip is to go.

### 31.4 Summary

| # | site | argument | strength |
|---|---|---|---|
| 3 | `break`, `continue`, `decl`-symbol | legacy aborts or asserts | **strong** — corpus-independent |
| 1 | nil `for` condition | no producer in C/C++/Python | medium — Jimple/Solidity unread |
| 1 | expression code operand | no producer found | weak — open-ended guard |

Together with §29 and §30 (0 declines over 8 660 corpus tests across four
frontends), this is the state of the case for deleting `goto_convert_rec`. It is
not yet a proof, and the honest summary is that **three of the five sites can be
turned into aborts today, one is very likely dead, and one needs real work** —
plus Solidity, still unmeasured here.

## 32. Option F re-scoped: the spelling domain is 83 values, not an enum (2026-08-08)

§16.3 left Phase 0 with one open question and a revised sizing: *"add one
excluded field to two kinds, repoint one reader, run the suite."* Phase 2 is
gated on that spike, so before spending §10's estimated days on it, the premise
is worth checking. It does not hold.

### 32.1 The measurement

`#cpp_type` is written from five places. The clang C frontend's builtin-type
switch (`clang_c_convert.cpp`) alone assigns **83 distinct spellings**:

| class | count | examples |
|---|---:|---|
| ARM SVE / vector builtin names | **56** | `__clang_svint32x4_t`, `__clang_svbfloat16x2_t`, `__SVCount_t` |
| C/C++ scalar spellings | 27 | `signed_char`, `unsigned_long_long`, `char8_t`, `wchar_t`, `__int128`, `_Float16`, `bool`, `void`, `_ptrmem`, `__intcap` |

Plus the other writers: the Solidity frontend sets `bool`, `void`,
`signed_char`, `unsigned_char`; the Python frontend sets `char`, `float`,
`double`, `long_double`.

### 32.2 What that does to the design

§5.2's Option F is `enum class c_spelling` on `signedbv_type2t` /
`unsignedbv_type2t`. Two things in the measurement contradict its shape:

1. **The domain is not small or closed.** Two thirds of it is ARM SVE builtin
   names, which track a vendor extension and grow with LLVM. An enum over them
   is a maintenance liability, and they are exactly the values that carry no
   semantics for the one semantics-bearing reader.
2. **The values do not live on two kinds.** `bool`, `void`, `float`, `double`,
   `long_double`, `_ptrmem` and the 56 vector names are set on types that are
   not `signedbv`/`unsignedbv`. A field on those two kinds carries the 27-value
   scalar subset at best, and the rest still needs the `irept` key — so W3 is
   not removed, which is the entire point of B-4.

### 32.3 The re-scope this implies

The split the measurement suggests, and which §5.2 did not consider:

- **Semantics vs presentation is a real seam here, and it falls along the same
  line.** `clang_cpp_adjust_expr`'s catch-matching — §5.2's argument for why
  `#cpp_type` is semantics, not presentation — consumes scalar spellings. The
  56 vector names reach only `cpp_expr2string` and `goto2c/expr2c`, which are
  presentation. So the typed field only has to carry the scalar subset for the
  semantic reader; the rest can stay a string, or move to a presentation-only
  channel.
- **That makes Phase 0's question 3 the wrong first question.** Verdict and
  counterexample-text parity over `esbmc-cpp` matters, but only after the field
  covers a domain it can actually represent. The first question is now: *does
  catch-matching ever see a non-scalar spelling?* If no, Option F applies to a
  27-value subset on more than two kinds, and B-4 is a partial removal rather
  than a removal. If yes, Option F does not close B-4 at all.

**This does not re-open the §16 conclusions.** The two design risks §16.1/§16.2
retired — the field staying out of equality and hashing, and spellings surviving
canonicalisation — are unaffected; they were about the *mechanism*, and the
mechanism is sound. What changes is the *scope* the mechanism has to cover, and
therefore whether it closes B-4 or only shrinks it.

Recorded rather than acted on: this is a plan correction, and the plan's own
gate (§Phase 0, "a recorded answer either way") is what it feeds.

## 33. What catch-matching actually sees: four spellings (2026-08-08)

§32.3 reformulated Phase 0's first question as *"does catch-matching ever see a
non-scalar spelling?"* — because the answer decides whether Option F closes B-4
or only shrinks it. Measured here.

### 33.1 Method and result

One `fprintf` at the single `type.cpp_type()` read in
`clang_cpp_adjust_expr`'s exception-id builder — the semantics-bearing reader,
and the only one §5.2's argument rests on — run over every C++ suite:
`esbmc-cpp/cpp`, `esbmc-cpp11/14/17/20/23` and `esbmc-cpp/try_catch`, **949
test directories**, `test.desc` flags replayed.

**Four distinct spellings reach it, on 94 tests:**

```
double   float   signed_char   signed_int
```

Four of the 83 in §32.1, all scalar, and **no vector name**. `bool`, `void`,
`char8_t`, `__int128`, `_ptrmem` and the 56 SVE names never arrive.

### 33.2 What this does and does not settle

It settles the *shape* of the answer: the semantic reader consumes a tiny
scalar subset, so a typed field carrying the scalar spellings serves it. The
remaining 79 values reach only `cpp_expr2string` and `goto2c/expr2c`, both
presentation.

It does **not** settle reachability, and the argument I expected to close it is
not available. I went looking for a spec-level prohibition — sizeless SVE types
being ineligible as exception objects would make the 56 vector names
unreachable *by construction* rather than merely unobserved. The ACLE documents
sizeless-type restrictions on struct/union/class members, `sizeof`/`_Alignof`
operands and array element types, but **no restriction on throw-expressions or
catch parameters**. So the vector names are unobserved over 949 tests, which
after §30.2 is evidence and not proof.

#### 33.4 Superseded in part (2026-08-17)

§33.3's "go for the scalar subset, not a B-4 closure" reads as though the
semantics half can be taken now and the presentation half deferred. Measurement
in `scope-clang-c-irep2.md` §106 shows the two are coupled: the printers need the
spelling to tell `char` from `int8_t`, which is the same question catch-matching
asks, so a field carrying only the four catch-matching spellings does not serve
them. The options were scoped in `scope-c-spelling-carriage.md` (deleted
2026-10-01; see git history). The tree settled the question without choosing
among them: `#cformat` crosses the seam as an unreflected field on the constant
kinds (#7864) and `#cpp_type` as one on the bitvector and float type kinds (§80).
B-4 is still not met, because the printers and the exception-id builder read the
spelling off legacy nodes (`cpp_expr2string.cpp`, `goto2c/expr2c.cpp`,
`c_expr2string.cpp`, `clang_cpp_exception_id.cpp`), and three `#cformat` readers
were missed by that scope's census: `clang_c_convert.cpp:211` (a bitfield width,
semantic), `solidity_convert_expr.cpp:1120` and `util/expr/array2string.cpp:16`.
How `LLONG_MIN` and hex literals should print is still undecided.

## 33.3 Consequence for Phase 0

The go/no-go the phase asks for, with what is now known:

- **Go, for the scalar subset.** A typed field on the kinds that carry scalar
  spellings serves the one semantic reader, and §16's mechanism conclusions
  (excluded from `fields`, no interning) hold.
- **Not a B-4 closure.** The 79 presentation-only spellings still need a
  carrier, so `#cpp_type` survives unless they move to a presentation channel
  of their own — which is a second, separable piece of work that §5.2 did not
  scope.
- **Sizing.** §16.3's "add one excluded field to two kinds, repoint one reader"
  is right *for the semantic half* and wrong for B-4 as a whole. The honest
  estimate splits: days for the semantic half, unscoped for the rest.

The remaining risk is the one §33.2 names — that a spelling outside the four
reaches catch-matching on input the corpus does not contain. Cheapest guard:
assert on an unexpected spelling in the typed-field prototype and let the suite
say so, rather than trying to enumerate the domain up front.

## 34. The break/continue equivalence §31.1 assumed (2026-08-08)

§31.1 argued three fallback sites can become aborts because their legacy
counterparts abort. That argument has a premise it did not state: **the native
arms must set `targets.break_set` / `continue_set` wherever legacy does.** If
native ever left one unset that legacy would set, the decline is a *safety net*
and replacing it with an abort would break working programs. Established here.

### 34.1 The four set points correspond, and so does their ordering

Both paths establish loop targets in exactly four places, and — the part that
matters — both do it **before** converting the body a `break`/`continue` could
appear in:

| construct | native: set | native: body | legacy: set | legacy: body |
|---|---:|---:|---:|---:|
| `while` | 1125-1126 | 1136 | 1434-1435 | 1439 |
| `do`/`while` | 1205-1206 | 1213 | 1503-1504 | 1508 |
| `for` | 1351-1352 | 1360 | 1357-1358 | 1370 |
| `switch` | 1435 (break only) | 1440 | 1599 (break only) | — |

`switch` sets `break` and deliberately leaves `continue` alone on both sides —
legacy says so in a comment (*"continue stays as is"*) — so a `continue` inside a
switch inside a loop keeps the enclosing loop's target either way. The restores
correspond too: `break_continue_targetst` / `break_switch_targetst` saved at
entry and restored at the matching point in all four arms.

No other native arm establishes or clears a loop target. `block`, `label` and
`switch_case` recurse with whatever `targets` holds, as their legacy
counterparts do.

### 34.2 What follows

The premise holds, so §31.1's argument stands: reaching those three sites means
the legacy path aborts, and the fallback cannot rescue anything.

**The change is still not made here, deliberately.** Converting the sites to a
direct abort has no functional gain — both paths abort — and a real downside if
this enumeration missed a path: today's behaviour degrades to legacy's
diagnostic, an abort degrades to a crash on a program that might have worked.
The asymmetry says wait. The change becomes forced, and safe, at the moment the
fallback is deleted, which is when the enumeration is load-bearing anyway.

Recorded so the premise does not have to be re-derived then.

## 35. The branch validated against every local suite (2026-08-09)

Every section from §21 on gated on the suites the change plausibly touches — C,
C++, Python subsets. That leaves a gap worth closing before review: this branch
edits `goto_convert_functions.cpp`, which every frontend goes through, and CI
has not run on it (the checks have been queued since the first push). So the
remaining suites were run locally.

### 35.1 What had not been run, and the result

`esbmc-cpp11/14/17/20/23`, `jimple`, `cstd`, `esbmc-unix2`, `esbmc-old`,
`goto-binary`, `goto-transcoder`, `ir-ra` — **1 022 tests, 8 failures**. Plus
the unit suite: **663/663**.

All eight fail identically on the merge-base (`9a3d7e8a6c`) with only the four
changed files reverted, so **none is a regression**:

| test | suite |
|---|---|
| `ra-fmod-inf-nan`, `ra-log-nan`, `ra-pow-nan` | `ir-ra` |
| `ra-interval-lift-mul-rdn-both-tracked`, `…-rup-both-tracked-single` | `ir-ra` |
| `builtin-template`, `builtin-template-fail` | `esbmc-cpp14/template` |
| `cbmc_fpclassify` | `goto-transcoder` |

Five of the eight are floating-point/NaN or interval-rounding cases, which is
the profile of a known macOS-local divergence rather than anything this branch
could reach.

### 35.2 The measurement that would have caught a regression, and did not

This is a negative result, and worth recording as one: running the suites a
change *does not obviously touch* found nothing, on a branch where running the
suites it does touch had already found nothing. That is the expected outcome
and it is still worth the hour — the alternative was shipping fourteen commits
to a shared converter with three of five frontends unexercised.

The branch's local validation now stands at: C 1 681/1 684, C++ 752/755, the
above 1 014/1 022, unit 663/663, Python subsets clean, and byte-identity sweeps
over four option sets — all residual failures confirmed pre-existing against the
merge base. What is still unrun anywhere is **Solidity**, and CI.

## 36. Option F's premise, and the inversion it produces (2026-08-09)

§32 and §33 measured the `#cpp_type` domain and what catch-matching consumes.
Read back against §5.2, where Option F is argued, they do something sharper than
re-scope it: **they refute one of the two measurements the option rests on, and
they invert which frontend it fits.**

### 36.1 The refuted premise

§5.2 offers two measurements. The first — Solidity's classification is already
an `enum class SolType`, stringified only to cross the `irept` boundary — holds,
and I re-read it to check.

The second does not:

> *"`#cpp_type`'s value domain is the C type-keyword set … a `c_type` variable
> drawn from the same finite vocabulary. It is an enum wearing a string."*

The `c_type` variable is assigned from LLVM's builtin-type switch, not from a
type-keyword vocabulary. §32.1 counts **83 distinct values, 56 of them ARM SVE
builtin names** that track a vendor extension and grow with the toolchain. That
is not an enum wearing a string; it is a string doing string work. §5.2 now
carries the correction inline, because a design section that states a false
measurement is worse than one that states none.

### 36.2 The inversion

§5.2 hedges against one failure mode — *"if the equality asymmetry proves
unmanageable, fall back to Option B for Solidity only"* — and prescribes a split
where **C/C++ keeps Option F and Solidity falls back.**

Both halves are wrong, in opposite directions:

| | §5.2 expected | measured |
|---|---|---|
| the risk | equality/hashing asymmetry | **retired** by §16.1/§16.2: omit from `fields`, declare `excluded_field_bytes` |
| the obstacle | — | **domain openness**, §32.1 |
| C/C++ | Option F fits | **does not** — 83 values, 56 vendor-extension names, on kinds beyond the two |
| Solidity | falls back to B | **Option F fits best** — `SolType` is already a closed enum (`solidity_grammar.h:484`) |

So the split B-4 should take is the mirror image of the one written down: apply
Option F where the domain is genuinely closed (Solidity), and do not try to
force it onto the C/C++ spelling.

### 36.3 What this changes about Phase 2

Phase 2 reads *"land `c_spelling`/`sol_class` as typed fields, repoint the four
readers, delete the `irept` accessors."* Against the measurements:

- **`sol_class` — proceed.** Closed enum, one frontend, a serialization step to
  remove rather than an escape hatch to add. This is the part that was always
  sound, and it is now the part with evidence behind it.
- **`c_spelling` — do not land as specified.** It cannot represent its domain,
  so `#cpp_type` survives and the accessors cannot be deleted. §33 leaves a
  narrower option open — a typed field for the four scalar spellings
  catch-matching actually consumes, with the rest staying a string — but that is
  a *semantics/presentation split*, not the B-4 removal Phase 2 describes, and
  it deserves its own scope document rather than inheriting this one's name.
- **Phase 0's go/no-go is answerable now, without the prototype**: no-go for
  `c_spelling` as scoped, go for `sol_class`. The prototype §16.3 sizes at days
  would confirm a conclusion the measurements already reach, and its remaining
  question (verdict/counterexample parity) only matters for a field that is
  going to land.

Recorded as a plan correction. The next executable piece of B-4 is `sol_class`
on the Solidity kinds — which, being Solidity, needs the CI leg that the rest of
this branch has been waiting on.

## 37. `sol_class` leaves the program — and B-4 has nothing executable left (2026-08-09)

§36.3 named `sol_class` the next executable piece of B-4 and said it "was
always sound". Before writing its scope document, I checked where `#sol_type`
is actually consumed. The answer removes it from the program.

### 37.1 The attribute never crosses a frontend boundary

`#sol_type` is written and read through one pair of helpers
(`solidity_convert.h:68-75`):

```cpp
static void set_sol_type(typet &t, SolidityGrammar::SolType st)
{ t.set("#sol_type", SolidityGrammar::sol_type_to_str(st)); }
static SolidityGrammar::SolType get_sol_type(const typet &t)
{ return SolidityGrammar::str_to_sol_type(t.get("#sol_type").as_string()); }
```

Every file that mentions it — 17 of them — is under `src/solidity-frontend/`.
`grep` across `src/goto-programs`, `src/goto-symex`, `src/solvers`, `src/util`
and `src/irep2` returns **nothing**.

### 37.2 Why that disqualifies it as a B-4 item

B-4 is *"no `#`-attribute legacy escape hatch **into a shared pass**"*, and
§5.2's whole argument for Option F being legitimate rather than a reinstated
escape hatch is that `#cpp_type` reaches `clang_cpp_adjust_expr`'s
catch-matching — a shared, semantics-bearing consumer.

`#sol_type` has no such consumer. It is a frontend talking to itself: it holds
`SolType` on both sides and stringifies only because `irept` cannot hold an
enum. Nothing post-migration reads it, so **a typed field on `type2t` would
carry data no consumer wants**. §5.2's phrasing was right that this "removes a
serialization step rather than adding an escape hatch" — the refinement is that
the step to remove sits *inside* the frontend, and removing it needs no IREP2
change at all.

So the work is real but it is Solidity-frontend cleanup: stop routing
frontend-internal state through `irept`. It should be filed as such, and it does
not need the CI leg this branch has been waiting on, because it does not need
`type2t` to change.

(One caveat, stated rather than hidden: a *generic* `#`-attribute walk would
still see the key. Option D seamed `#member_name` and `#cpp_type` behind typed
`irept` accessors for that reason and did not seam `#sol_type`, which is
consistent with it never having mattered outside the frontend.)

### 37.3 What is left of B-4

| item | status |
|---|---|
| `c_spelling` | **no-go as scoped** (§36) — domain is open, 83 values |
| `sol_class` | **not a migration item** (§37) — no consumer outside the frontend |

B-4 as written has **no viable executable content left.** That is not a failure
of the work; it is the measurements arriving. Two things survive it:

1. The **semantics/presentation split** §33 left open — a typed field for the
   four scalar spellings catch-matching consumes, the rest staying a string.
   Real, smaller than B-4, and needing its own scope document and name.
2. The **Solidity frontend cleanup** above, which is not this program's.

Phase 2 should be struck from the phase list rather than left as a gate on
Phases 5-9, which §6 already notes are independent of B-4. The program's
executable frontier is therefore Phase 3 (the Python flip) and Phase 4 (extract
the construction kit) — neither of which is blocked on anything measured here.

## 38. Phase 4's kit already exists (2026-08-09)

Phase 4 reads: *"Before touching a second frontend, factor what Python learned
into shared helpers: the width-reconciliation idiom
(`c_implicit_typecast_arithmetic` on `expr2tc`), the resolved-source `ns.follow`
pattern, the operand-surgery recipe. Without this, four frontends re-derive the
same lessons at four times the cost."* Checked before executing it, as §36 and
§37 were. Two of the three are already shared; the third is not code.

### 38.1 Width reconciliation — shared, with the IREP2 overload, already used

`c_implicit_typecast_arithmetic` lives in **`src/util/lang/c_typecast.h`** — a
shared location, not a frontend — and is declared **twice**: the legacy
`exprt &` form and

```cpp
bool c_implicit_typecast_arithmetic(expr2tc &expr1, expr2tc &expr2,
                                    const namespacet &ns);
```

Python already calls the `expr2tc` overload directly
(`python_adjust.cpp:403, 454, 489`). There is nothing to extract: the helper
Phase 4 names as its first deliverable is the helper the pathfinder frontend is
using.

### 38.2 The resolved-source follow — shared, and not Python-specific

`namespacet::follow` has a native IREP2 overload in
**`src/util/symtab/namespace.h:21`**, whose own comment states the point —
*"mirroring follow(typet) without the back-migrate → follow(typet) →
forward-migrate detour (hot path)"*. Its users span `goto-programs` (7 files),
`clang-cpp-frontend` (5), `pointer-analysis` (3) and `util/lang` (5), not just
Python. It is already the shared pattern.

What *is* Python-specific is `python_adjust::resolve_source` — but that is the
adjuster's member/index source resolution, a Phase 3 concern, not a
construction idiom another frontend would inherit.

### 38.3 Operand surgery is a rule, not a helper

The third item cannot be extracted because it is not code: *mutate an operand
in place through `Foreach_operand`; never round-trip a resolved subtree through
`migrate_expr_back` → `migrate_expr`, which reverts resolved `member2t`/`index2t`
sources to by-name `symbol_type2t`.* That belongs in prose, and this section is
where the next frontend will look for it.

### 38.4 What Phase 4 actually needs

Not a refactor — a pointer. For whoever opens `scope-jimple-irep2.md`:

| lesson | where it already lives |
|---|---|
| width reconciliation over `expr2tc` | `src/util/lang/c_typecast.h` — use the `expr2tc` overload, not `gen_typecast_arithmetic` on legacy `exprt` |
| symbol-type resolution over `type2tc` | `src/util/symtab/namespace.h:21`, `ns.follow(const type2tc &)` |
| operand surgery | §38.3 — in-place via `Foreach_operand`, never a round-trip |
| the min-promotion trap | `c_implicit_typecast_arithmetic` promotes sub-`int` widths to `int`; sub-`int` numpy dtypes must be narrowed back afterwards |
| `if2t` carries a location | the only value-level kind that does; §21.2, §26.2, §27 are three defects from forgetting it |

**Phase 4 is closed as already-done.** Three phases in a row (2, 4, and B-4's
content) have now turned out to be satisfied or misframed on inspection — the
later phases were written before the work that made them moot, which is the
ordinary fate of a plan that survives contact with its own execution. The
remaining executable phase is **3** (finish the Python flip), and then **5-9**,
whose gate on Phase 2 (Phase 8's text) is void now that B-4 has no content.

## 39. Phase 5 (jimple) is complete — and what Phase 6 inherits (2026-08-09)

`scope-jimple-irep2.md` closed at §31. Every expression kind
`jimple_expr::get_expression` can construct and every statement kind the body
dispatcher can construct is now built natively or left on the migrating default
with a stated reason; twenty-one PRs, all byte-identical, all mutant-checked.
Phase 5 named jimple "the pathfinder for the kit", and the kit it produced is
not the one Phase 4 predicted.

### 39.1 The transferable artefact is a diagnostic table, not code

§38.4 lists five construction lessons and their locations. Jimple added no
sixth: the shared helpers were already adequate, and every slice was mechanical
once the target was understood. What jimple actually produced is a way to tell
whether a migration has been *verified* or merely *not contradicted*.

The gate used throughout was A/B byte-identity of `--goto-functions-only`
(G3) plus a mutant that must change it. The mutant is the load-bearing half,
and it fails silently in five distinct ways:

| An unmoved mutant means | Response | jimple §|
|---|---|---|
| the corpus is thin | write a test | §20, §21.1 |
| the code is unreachable by construction | do not mirror the branch | §22.3, §23.1 |
| a caller downstream re-does the work | test in a position where it does not | §23.2, §30.1 |
| the printer normalises the field away | argue from source; do not claim it measured | §21.2, §24.1 |
| the mutation makes the operation invalid, and the error path is also a no-op | mutate to a valid alternative | §30.2 |

Only the second is a fact about the code. The other four are facts about the
harness, and three of them read exactly like the second if not chased.

Two procedural rules go with it:

- **Census before writing.** Five of jimple's expression kinds occur zero times
  in its corpus. One of them (`nondet`) was migrated before this was known, and
  its byte-identity claim held for nine PRs because nothing executed the
  override (§28). A single census, run once, prices every construct at the
  start.
- **Corrupt the arm, do not delete it** (§27.1). Deletion asks whether an arm is
  *necessary*; a correct migration slice never is, because producing identical
  output is the premise of the gate. Only corruption asks whether it *runs*.
- **Anchor mutants to the native function.** The parallel-method technique
  leaves a near-twin of every override a few hundred lines away, and a
  text-targeted mutant that hits the legacy copy returns a false zero (§26.3).

### 39.2 A program-level defect jimple surfaced

`scope-jimple-irep2.md` §16 blocked its largest slice on whether
`c_typecastt::implicit_typecast`'s two copies agree. They did not:
`do_typecast`'s irept copy folds a cast of a constant and its `expr2tc` copy did
not, so a literal assigned to a differently-typed lvalue folded on one path and
not the other. Fixed in **#6873** with a differential harness in
`unit/util/c_typecast.test.cpp`.

That is not a jimple defect. Every frontend in Phases 6-9 implicit-casts at
assignment, and each would have inherited it. It is the second divergence found
between these independently-written copies, after the `floatbv` omission the
same test file documents — which is itself a standing reason to run the
differential harness whenever either copy is touched.

`scope-coupled-arith-assign-conversion.md` §20 records the seven *structural*
gaps that remain between the two `implicit_typecast_followed` copies. Four are
C++-shaped (references, pointer-to-member, derived-to-base, string-to-array) and
are dormant for jimple and Python but **live for Phase 7 (clang-cpp)**, which
should treat §20.1 as its own pre-flight list.

### 39.3 Next

Phase 6 is **clang-c** (971 mentions, 49 already IREP2). Its first action is the
census §39.1 asks for, not a slice. Phase 3 (the Python flip) remains open and
independent.

## 40. Phase 7 (clang-cpp) opened (2026-09-10)

`scope-clang-cpp-irep2.md` is the scope doc, following §6's instruction that
each of Phases 5-9 opens its own. Re-censused at master `35db62c320`: clang-cpp
is 643 legacy mentions, **0** IREP2, 7 559 LOC, over a 2 842-test corpus.

Two findings decide its sequencing, and neither is a slice.

**The typecast pre-flight §39.2 named is entirely open.** All seven §20.1 gaps
are still present: the irept `implicit_typecast_followed` is 163 lines
(`c_typecast.cpp:602-765`), the `expr2tc` copy 67 (`:766-832`), and *none* of
the C++-shaped arms — references, pointer-to-member, derived-to-base,
string-to-array, `#reference`, qualifier warnings, `incomplete_array` — is in
the IREP2 copy.

Two of them cannot be ported at all as things stand.
`is_lvalue_or_rvalue_reference` tests two irept *attributes*, and
`pointer_type2t` has only `subtype` and `carry_provenance`, so a C++ reference
and a plain pointer are the same IREP2 node (`migrate.cpp:205`). Unlike
§113.3's attributed integer, this one is not cosmetic: the arm decides whether
`T& F(T& a) { return a; }` returns `&a` or a typecast. Item 1 needs
`pointer_type2t` to carry the reference kind first — a W2-class representation
change on the phase's critical path.

Instrumenting the arms over a stride-10 `regression/esbmc-cpp` sample (283
runnable tests) prices it: the reference arm fires in **199** tests,
derived-to-base in **198**, the source-reference dereference in 87,
string-to-array in 6, and pointer-to-member in **0**. Every test in the sample
fires at least one, so no first slice can be verified while they are missing.
The zero is §39.1's census rule paying for itself — do not port item 2 on the
strength of its being listed.

**Phase 6's pass is not extensible, and does not decompose like the legacy
one.** `clang_cpp_adjust` derives from `clang_c_adjust`, which declares 15
virtual members, 13 of them overridden. `clang_c_adjust_irep2` declares **0**,
and it deliberately unified `adjust_ifthenelse`/`adjust_while`/`adjust_for`
into a single `adjust_statement_condition` — so `clang_cpp_adjust::adjust_while`
has no seam to attach to. Retrofitting virtuals would re-import the seams that
unification removed. The option that follows from merged work is a shared arm
table, extending #7455's change that made the arm order data rather than
control flow. Pricing that is Phase 7's first task; getting it wrong means
re-doing Phase 6 inside Phase 7.

There is also no `--clang-cpp-irep2-adjust-only` counterpart yet, so Phase 6's
whole instrument — one binary A/B'd against itself — does not exist here. A
census by verdict waits on it.

## 44. A code type loses its arguments' base names (2026-09-14)

`scope-jimple-irep2.md` §34.1 states that a code type round-trips: that
`migrate_type_back` restores the argument identifiers and the ellipsis, and that
"the argument `#base_name` it does not restore has no reader". The first half is
right. The second half is wrong, and it cost twelve broken tests to find.

`code_type2t` reflects `arguments`, `ret_type`, `argument_names` and `ellipsis` --
nothing else per argument. So an argument's `#base_name` has nowhere to live, and
`migrate_type_back` cannot restore what was never carried. The identifier does
survive, because `code_typet::argumentt::set_identifier` writes `#identifier`
(`std_types.h`), which is the field `cmt_identifier` and `get_identifier` both read.

Pinned in `unit/util/migrate.test.cpp` ("a code argument keeps its identifier and
loses its base name"), so the distinction is checkable rather than re-derived.

### 44.1 The reader

`clang_cpp_convert_vft.cpp:471`, in the loop that adds a thunk's argument symbols:

```cpp
irep_idt base_name = arg.get_base_name();
```

Converting three writes in that file to store IREP2 -- two thunk code types and one
symbol type -- broke **12 of 1 058** `esbmc-cpp/cpp` tests:
`functional{,_fail,_fail2}`, `github_5868_function_signatures{,_fail}`,
`github_7540_{capacity_fail,capacity_write_fail,precision}`,
`ostringstream_str{,_fail}` and `pmr_memory_resource{,_fail}` -- all
standard-library models, which is where thunks are generated. The change is
reverted; the suite returns to the 6 failures master has anyway.

### 44.2 The rule, and why jimple did not show it

§34.1's claim was measured, and on jimple it holds: jimple writes its argument
base names and never reads one back off a round-tripped type. The generalisation
from that to code types in general is what failed.

**A code-type symbol may be stored IREP2-side only where no consumer reads an
argument's `#base_name`** -- until there is a field to restore it from. §44.4 adds
one.

### 44.3 The diagnosis this section first shipped was wrong

It named `#identifier` rather than `#base_name`, on the reasoning that
`migrate_type_back` calls `set_identifier` while the thunk builder reads
`cmt_identifier`, and that those are different fields. They are different *fields*
-- `irep.cpp` maps `cmt_identifier` to `#identifier` and `a_identifier` is plain
`identifier` -- but `argumentt` overrides `set_identifier` to write the comment one,
so the round trip preserves it. A four-line unit probe printing both fields after a
round trip settled it in one build. It should have been written before the
section, not after.

### 44.4 The field, and the slice it unblocks

`code_type2t` now carries `argument_base_names`, **unreflected**. Unreflected is
the point rather than an economy: a parameter's spelling is no part of the function
type (C11 6.7.6.3p15, the same clause §144 turned on), so two signatures differing
only there must still hash and compare equal. A reflected field would have made
them distinct and re-opened exactly the divergence §144 closed.

It rides the pattern `struct_type2t::alignment` already uses -- a defaulted
trailing constructor argument plus `excluded_field_bytes` -- so
`fields_cover_class` passes and no `with_type` specialisation is needed. Both
migrate arms carry it, and the back arm tolerates its absence, since a frontend
that builds a `code_type2tc` directly supplies no base names.

The unit case that pinned the loss now pins the carriage, and asserts the
equality property alongside it: changing one argument's base name leaves
`migrate_type` returning the same type.

With that, the §44.1 slice works. The three writes in
`clang_cpp_convert_vft.cpp` -- two thunk code types and one symbol type -- are
converted, and `esbmc-cpp/cpp` is back to **6 failures out of 1 058**, the six
master fails anyway (`ch8_5`, `github_7433*`). The 26 C++ probes of
`scope-clang-cpp-irep2.md` §9-§10 abort nowhere, the Solidity suite is 525/525, and
the unit suite is 874/874.

## 45. A struct component loses its base name, and that blocks the rest of B-2

§44.4 closed the code-type half of this. The struct half is the same defect with a
larger blast radius, and it is what stops the remaining struct-typed symbol writes
from moving.

`struct_type2t` carries `members`, `member_names` and `member_pretty_names` --
nothing else per component. So a component's `#base_name`, and any other attribute
on it, is dropped by `migrate_type`. `unit/util/migrate.test.cpp` ("a struct
component loses its base name") pins exactly that: `name` and `pretty_name` survive,
`#base_name` and an arbitrary `#member_attr` do not.

### 45.1 The measurement

Converting the two vtable struct-type writes in `clang_cpp_convert_vft.cpp` to store
IREP2 fails **653 of 1 058** `esbmc-cpp/cpp` tests. Not a subtle regression: the
thunk builder takes its symbol name straight from the component,

```cpp
thunk_func_symb.name = component.base_name();
```

so every vtable component arrives with an empty base name and every thunk symbol is
misnamed. Reverted; the suite returns to master's 6 failures.

### 45.2 Why the earlier caution was right for the wrong reason

`scope-clang-c-irep2.md` §139.3 declined to convert `pad_type_symbol` on the
grounds that a padded struct's derived legacy form "loses what `migrate_type_back`
does not restore", naming the `width` attribute and `#bitfield`. The conclusion
holds; the reason given does not.

A struct's legacy `width` is set in exactly one place in the tree --
`jimple_file.cpp:158` -- and read only by jimple's own `newarray` arms. No C or C++
struct symbol carries one, so losing it could not have been the blocker there. The
blocker is the component base name, which every C++ vtable depends on.

That distinction matters for the next attempt: it is not padding or bitfields that
make a struct symbol unsafe to store IREP2-side, it is per-component metadata, and
the fix is the §44.4 one applied to components rather than arguments.

### 45.3 What closing it would take

An unreflected `member_base_names` on `struct_type2t`, carried by both migrate
arms, exactly as `argument_base_names` now is for code types. Unreflected for the
same reason: a member's spelling is not part of the struct's identity, and making
two otherwise-identical structs compare unequal would be a worse defect than the
one being fixed.

It is a wider change than the code-type one -- `struct_type2t` is far more heavily
used, `union_type2t` shares its data base, and the field has to thread through
`fields_cover_class` -- so it wants its own PR and its own gate rather than riding
this one. With it, `pad_type_symbol`, the two vtable struct types, and
`scope-jimple-irep2.md` §32.5's two completion sites all become tractable.

## 46. `member_base_names` landed -- and §45 named the wrong field (2026-09-14)

§45.3's field exists: `struct_type2t::member_base_names`, populated by `migrate_type`'s
struct arm and written back by `migrate_type_back`'s, and left out of `fields` so a
member's spelling is no part of the struct's identity. `union_type2t` needed no
change -- it is a sibling of `struct_type2t`, not a subclass, and no union component
in the tree carries a base name. `fields_cover_class` is satisfied by
`excluded_field_bytes = sizeof(std::vector<irep_idt>)`, the field placed next to
`member_pretty_names` so it packs against a same-size neighbour rather than into
padding.

### 46.1 The field §45 named does not exist on a component

§45 says the dropped attribute is `#base_name`. It is not. Two different fields
share one accessor name:

| class | accessor | reads |
|---|---|---|
| `struct_union_typet::componentt` | `get_base_name()` | `base_name` (`std_types.h:121`) |
| `code_typet::argumentt` | `get_base_name()` | `#base_name` (`std_types.h:337`) |

The vtable writer and the thunk builder both use the plain one --
`vt_entry.set("base_name", comp.base_name())` and
`thunk_func_symb.name = component.base_name()`
(`clang_cpp_convert_vft.cpp:311,375`) -- and every `cmt_base_name` writer in the
tree is on a function parameter, never on a struct component. So
`member_base_names` carries `base_name`, and §44's `argument_base_names` carries
`#base_name`; they are not the same field under two names.

This is the second consecutive section whose first diagnosis came from an
accessor's name rather than its body (§44.3 was the first). Read the accessor.

### 46.2 What it does not unblock, measured

The two vtable struct-type writes still cannot flip, and the base name was not the
only reason. The same builder puts `virtual_name`, `access`, `is_rtti_name` and
`is_vtptr` on components, and reads three of them back: `virtual_name` at
`clang_cpp_convert_vft.cpp:737` (the override switch map),
`clang_cpp_destructor_call.cpp:35` (matching a destructor entry) and
`is_rtti_name`/`is_vtptr` in the value builder and the destructor walk. None has a
field on `struct_type2t`.

So the base name is one of a family. Censusing what the five frontends write on a
component,

```sh
grep -rnoE '(component|comp|vt_entry|new_compo|base_comp|c)\.(set|set_)[a-z_]*\("[^"]+"' \
  src/clang-cpp-frontend src/clang-c-frontend src/solidity-frontend \
  src/python-frontend src/jimple-frontend | grep -oE '"[^"]+"' | sort | uniq -c
```

gives thirteen attributes beyond `name` and `pretty_name`: `access`, `base_name`,
`from_base`, `internal`, `is_base_subobject`, `is_pure_virtual`, `is_rtti_name`,
`is_virtual`, `is_vtptr`, `virtual_name`, `#base_owner`, `#is_sol_virtual` and
`#is_sol_override`. Nine of them, `base_name` included, have a reader somewhere in
the tree; only `from_base`, `internal` and the two `#is_sol_*` have none.

That changes what the next slice should be. Adding a vector per attribute does not
scale past the second one, and each addition costs another `excluded_field_bytes`
adjustment. The alternative is one unreflected carrier holding each component's
leftover `irept` -- everything the reflected fields do not already describe -- which
`migrate_type_back` uses as the component's starting value before overwriting
`type`, `name` and `pretty_name`. That closes the whole family at once, including
the `#member_attr` the unit test still records as dropped, and is what the vtable
types and `scope-jimple-irep2.md` §32.5 need. It wants its own measurement: the cost
is an `irept` per component on every struct type in the program.

It would not reach `pad_type_symbol`, and §45.3 was wrong to list it. What blocks
that one is `#bitfield` and `#extint`, which sit on the member's *type*, not on the
component: `migrate_type_back` rebuilds an `unsignedbv_typet(width)` bare, so a
round-tripped bit-field pad changes arm in `add_padding` (`padding.cpp:193` ->
`:218` -> `:225`). A per-component carrier cannot see them.

### 46.3 A note for whoever writes that slice

`migrate_type_back_uncached` reached 15 on the complexity gate's `core > 15`
threshold with this section's single `if` added, so the next per-component field
would have blocked the gate. The struct and union back arms were copies of one
component loop differing only in that line; they are now one
`migrate_components_back` helper, which takes the function back under the ceiling.
Extend the helper, not the arms.

Two more things that slice has to get right, both found by review of this one.

`base_name` is not a comment field: no leading `#`, so `irept::is_comment` routes
it to `named_sub`, which `irept::operator==` compares. Writing it unconditionally
would insert an empty key on every C struct component and stop the round trip being
the identity on the legacy side. The carrier must write only what it has --
`migrate_components_back` now guards on `!empty()`, and the unit test pins a
component that had no base name gaining none.

The round trip is **not length-preserving** on an unreflected member vector: zero
entries in, `members.size()` entries out. That is safe only while the field is
unreflected. `migrate_symbol_type`'s round-trip assertion (`migrate.cpp:475`)
compares with `==`, so today it cannot see the asymmetry; reflect the carrier and it
fires on every struct symbol in every DebugOpt build.

Finally, a test note. The first cut of this section's unit test gave the component
the same spelling for `pretty_name` and `base_name`, and two mutants that write one
vector into the other's slot survived the whole 50-case suite -- the three vectors
are pushed on consecutive lines and passed to the helper in a row, so crossing them
is the likely edit. Spell every name differently in a test over per-component
metadata.

## 47. The vtable struct types need no new field after all (2026-09-14)

§46.2 proposed one unreflected carrier for the whole per-component attribute
family. Reading what the two vtable readers actually need says otherwise: every
attribute they read is already recoverable from a *reflected* field, so the slice
is to stop reading the unreflected one rather than to carry it.

### 47.1 What the vtable type's components carry

| attribute | set at | recoverable from |
|---|---|---|
| `name` | `:308`, `rtti_name_component` | reflected |
| `pretty_name` | `:318`, `rtti_name_component` | reflected |
| `base_name` | `:311`, `rtti_name_component` | §46's `member_base_names` |
| `virtual_name` | `:319` | **its own `pretty_name`** -- `:318` and `:319` are set from the same expression, `comp.get("virtual_name")` |
| `is_rtti_name` | `rtti_name_component` | **the component name**, which is exactly `rtti_name_component_id(vt_name)` |
| `access` | both | nothing reads it (below) |

So both readers can be rewritten against reflected data:
`clang_cpp_convert_vft.cpp:737`'s override switch map keys on
`compo.get("virtual_name")`, which equals `compo.pretty_name()` for every entry it
walks; `clang_cpp_destructor_call.cpp:35` compares a vtable entry's `virtual_name`
against a class method component's, and only the vtable side needs to change.
`is_rtti_name` is a name test against the same helper that produced the name.

`is_vtptr` is not in the table because `add_vptr` puts it on the *class* type, not
the vtable type, so it is out of this slice; when the class types move, note that a
class method component's `virtual_name` is the *ultimate overridden* method's id
(`annotate_virtual_overriding_methods`), which is genuinely extra information and
not derivable from that component's own names.

### 47.2 `access` on a component is write-only

`struct_union_typet::componentt::get_access()` (`util/irep/std_types.h:131`) has
**no caller** in `src/` or `unit/`. `set_access` has five, plus three `set("access",
…)` in the vtable builder. The field is written and never read, so the seam need not
carry it and a later PR can delete the writes.

### 47.3 Consequence for §46.2

The leftover-`irept` carrier is not needed for this slice and should not be built
for it. It would also work against the bars: a generic legacy-attribute carrier is
exactly the escape hatch B-4 forbids, and it would let a frontend keep depending on
legacy component metadata indefinitely. Derive from reflected data, or from the name
as `restore_padding_flag` does (§137); carry a field only where the information
exists nowhere else.

### 47.4 Both writes now store IREP2 -- and §45.1's cause was wrong

With the two readers rewritten, `add_vtable_type_symbol` stores
`migrate_type(st)` and `add_vtable_type_entry` appends to the IREP2 type
directly. `regression/esbmc-cpp/cpp` is **6 failures of 1 060**, master's
baseline, and the whole `esbmc-cpp` tree is 8 of 3 155 -- the two extra pass when
re-run serially.

Three measurements on that state, each a rebuild plus the full label:

| change | failures |
|---|---|
| both readers rewritten | 6 |
| forward arm pushes an empty base name per component | **6** |
| `is_rtti_name` reader restored | 655 |
| `virtual_name` reader restored | 655 |

The second row keeps the vector's length -- dropping the pushes altogether would
trip `struct_type2t`'s length assertion on the first appended entry -- so it
isolates the base names' *content*, which is what a reader would need. Nothing
does. So §46's `member_base_names` is **not** what unblocks this, and §45.1 named
the wrong consumer. The thunk builder's `component.base_name()` reads the component
passed at `clang_cpp_convert_vft.cpp:104`, which is the **class** type's method
component, not the vtable type's -- and class types still store IREP1, so that
read never crosses this seam. §46 inherited the error.

The real cause is either lost attribute on its own: the rtti entry is the first
component of every vtable, so failing to recognise it sends `@rtti_name` into
`switch_map.find`, which misses, and the assertion at
`clang_cpp_convert_vft.cpp:753` fires on every polymorphic program. `virtual_name`
does the same for every other entry.

§46's field stays correct on its own terms -- a component's base name now survives
the round trip, pinned by a unit test -- but it is not on this slice's critical
path, and the 653-failure figure belongs to `virtual_name`.

Tests: `regression/esbmc-cpp/cpp/github_4715_vtable_thunk_irep2{,_fail}`, a
two-base hierarchy dispatching through the second base. Both halves change verdict
when either reader is restored; neither moves when the base names are dropped,
which is the measurement above in test form.

## 48. The thunk symbols, and §44's field gets an end-to-end gate (2026-09-14)

Three of the vtable builder's remaining B-2 writes go together, because two of
them were feeding the third.

`add_thunk_method` wrote the component's legacy type into the symbol, read it
straight back out, adjusted the `this` argument, and wrote it again through
`migrate_type`. The first write was never observed: `set_thunk_name` touches only
the symbol's name. It now builds the adjusted type from `component.type()`
directly and writes once.

`add_thunk_method_arguments` then had the same shape one level down -- legacy type
out, `#identifier` written on each argument, legacy type back in. It reads
`code_type2t` instead: the argument types come from `arguments`, the base name a
symbol is named after from `argument_base_names`, and the new identifiers are
assembled into a fresh `code_type2tc`. The legacy round trip goes with it.

### 48.1 What the slice moves, and what §44's gate already was

Making `migrate_type`'s code arm push an empty base name per argument takes
`regression/esbmc-cpp/cpp` from 6 failures to **18**:

```
functional, functional_fail, functional_fail2,
github_5868_function_signatures, github_5868_function_signatures_fail,
github_7540_capacity_fail, github_7540_capacity_write_fail,
github_7540_precision, ostringstream_str, ostringstream_str_fail,
pmr_memory_resource, pmr_memory_resource_fail
```

An argument symbol is named `<thunk>::<base_name>`, so an empty base name collides
every argument of a thunk onto one symbol id.

**That gate is not new, and an earlier draft of this section claimed it was.** §44.4
already converted the thunk's type write, after which the argument loop read the
base name back off `migrate_type_back`'s restoration (`migrate.cpp:3160`) via
`arg.get_base_name()` -- the line §44.1 calls "The reader". The 12 tests have gated
the field since then.

What this slice moves is the *shape* of the dependency, and that is measurable.
Disabling the back arm's restoration alone now leaves all 12, plus
`thunk_multi_tu{,_fail}` and `github_4715_vtable_thunk_irep2{,_fail}`, green -- 16
of 16 -- where before it was the thunk path's only source of the name. The read is
direct, so `argument_base_names` is consumed as an IREP2 field rather than
recovered through a legacy attribute.

### 48.2 What pins the slice, stated exactly

The slice moves no verdict -- measured, not asserted: the `--symbol-table-only`
output for `pmr_memory_resource` (four-argument thunks) and `thunk_multi_tu` (the
duplicate-symbol path) is byte-identical to the previous commit's. So it adds no
verdict pair, and the honest accounting of what pins each half is:

- the base-name read is pinned by the 12 tests above, and now also directly by
  `regression/esbmc-cpp/cpp/github_4715_thunk_arg_symbols`, which asserts the two
  argument symbols `…::a::0` and `…::b::1` exist. It fails in 0.3s under the
  empty-base-name mutation, against 12 verdict flips.
- the identifier bookkeeping (`identifiers[i] = arg_symb.id` and the
  `code_type2tc` that carries it) is **not** pinned end to end, and was equally
  unpinned before: deleting it, or the legacy `arg.set("#identifier", …)` it
  replaces, leaves all 16 green on either version. Without it a thunk's formals
  alias the callee's own parameter symbols and values still flow.

A code type's `argument_base_names` are also inert *downstream* of this function in
the C++ path -- dropping them from the final `code_type2tc` changes no output -- so
the field earns its place at the point of construction, not after it.

### 48.3 A pre-existing false alarm this slice's probing found

An override whose *declaration* leaves its parameters unnamed gets empty
`#base_name`s from `clang_cpp_convert.cpp`, so all of them collapse onto one thunk
argument symbol and the thunk forwards the last actual for every parameter:

```cpp
struct Base { virtual ~Base() {} virtual int f(int, int) { return 0; } };
struct Derived : Base { int f(int, int) override; };
int Derived::f(int a, int b) { return a - b; }
int main() { Derived d; Base *b = &d; assert(b->f(5, 2) == 3); }
```

`VERIFICATION FAILED` on a program whose answer is 3; naming the parameters in the
declaration gives SUCCESSFUL. It reproduces identically on the previous commit --
`pmr_memory_resource`'s thunk prints `do_allocate((…)this, , )` on both -- so it is
not this slice's doing. It wants its own issue and a KNOWNBUG pair.

*Resolved (2026-11-30):* fixed by #8090 and pinned by
`github_8090_unnamed_override{,_fail}`. The example above verifies
SUCCESSFUL, and with `== 4` it fails, on `master` at `37ea052b5`.

## 49. Which converter-time writes can move, and which cannot (2026-09-15)

Phase 7's remaining B-2 sites split on a line that was not visible until a value
write was actually attempted.

### 49.1 A value write at conversion time cannot be migrated eagerly

`add_vtable_variable_symbols` ends with `vt_symb_var.set_value(values)`, a legacy
struct `exprt`. Converting it to `migrate_expr` **breaks**
`pmr_memory_resource{,_fail}` with a SIGSEGV inside BMC; the rest of
`regression/esbmc-cpp/cpp` is unchanged at 6.

The A/B of `--symbol-table-only` over five polymorphic tests says it is not a
rendering difference. Every function pointer in every vtable initialiser gains a
level-1 SSA suffix:

```
-    .c:@N@std@S@exception@F@~exception#=&~exception,
+    .c:@N@std@S@exception@F@~exception#=&~exception#&0#0,
```

so the migrated symbols are not at `level0`. The mechanism is already recorded, for
a different purpose, at `clang_cpp_language.cpp:152`: before `c_link` a translation
unit's own symbols are absent from what `migrate_namespace_lookup` resolves, and
`sym_name_to_symbol` then substitutes the expression's own type for the symbol's.
Type writes never met this because `migrate_type` needs no namespace -- which is
why every site converted so far, here and in §47 and §48, has been a type.

So the laziness of `symbolt::set_value(const exprt &)` is load-bearing at
conversion time, and converter-side B-2 is bounded to type writes until the
frontend stops naming symbols it has not yet linked. The adjust passes are not
bounded this way: they run after the link, which re-orders what is left.

### 49.2 `#member_name` blocks one more type write, and is derivable

`clang_cpp_convert.cpp:3160` writes `component_type`, a ctor/dtor code type
carrying `#member_name` (set at `:3139`) and read back at
`clang_cpp_adjust_code_gen.cpp:57` and `:150`. `code_type2t` has no field for it and
`migrate.cpp` carries none, so converting that write drops the class a vptr
initialisation belongs to.

It does not need a field. A ctor or dtor's first argument is `this`, so the class id
is the pointee identifier of `arguments[0]` -- the same move §47 made for the vtable
readers, and the same conclusion: derive from what the IREP2 type already holds
rather than widen the type. That is the next slice.

### 49.3 What did move

`clang_cpp_convert.cpp:2463`, the `array_init$` temporary's struct type. It is a
class struct type, so it was worth measuring rather than assuming after §47 showed
per-component metadata mattering: nothing reads this temporary's components, and
`regression/esbmc-cpp/cpp` stays at 6 of 1 061.

## 50. `#member_name` retired, and what actually blocks the ctor/dtor write (2026-09-15)

§49.2 proposed deriving a ctor's class from the `this` argument's pointee so that
`clang_cpp_convert.cpp:3160` could store IREP2. The derivation is right and has
landed; the *reason* §49.2 gave for the write being blocked was wrong, and
measuring it is what showed that.

### 50.1 The derivation

A ctor's or dtor's first argument is `this`, so `arguments().front()`'s pointee
identifier names the declaring class -- the same id `#member_name` held. Both
readers (`clang_cpp_adjust_code_gen.cpp:66` and `:159`) now go through one
`ctor_class_id` helper.

Measured before changing them, by printing the derived id against
`ctor_type.member_name()` at the reader: **420 observations over
`regression/esbmc-cpp/{cpp,inheritance,polymorphism_bringup,polymorphism_bringup_overload,destructors}`,
19 distinct pairs, no divergence.** The probe prints on *agreement* as well, which
is what makes the zero meaningful: an earlier version printed only on divergence and
its silence was indistinguishable from never running. Three named tests give 4, 6
and 27 observations.

The same probe over 40 `regression/python/class*` and `*inherit*` tests gives **0**
observations, so `gen_vptr_initializations` never runs on Python input and the
change cannot affect it.

The derivation is pinned by the corpus, not only by the probe: taking
`arguments().back()` instead of `front()` -- the plausible wrong edit, identical on
a one-argument ctor -- fails **610 of 1 061**.

With those two sites converted, `irept::member_name()` has **no reader left in the
tree**. The two clang-cpp writes go with it -- the one on a ctor/dtor code type and
the one `annotate_class_field` put on every field's type. The Solidity and Python
writes are now dead too; they belong to those frontends' own slices, and the
accessor's doc comment says so rather than continuing to name a reader that no
longer exists.

### 50.2 The write is blocked by the ctor/dtor pseudo return type, not by the name

`fd_symb->set_type(migrate_type(component_type))` fails **254 of 1 061**
`esbmc-cpp/cpp` tests. The cause is not `#member_name`:

```cpp
// src/util/irep/migrate.cpp:406-418
if (type.id() == "destructor")   return get_empty_type();
if (type.id() == "constructor")  return get_empty_type();
```

A ctor's or dtor's return type is a legacy pseudo-type, and `migrate_type` maps both
to `void`. `gen_vptr_initializations` opens by testing exactly those two ids, so
after migration every ctor and dtor looks like an ordinary void function, the pass
returns early, and no vptr is ever initialised. Nothing to do with the class name.

Closing it needs the ctor/dtor distinction to survive the seam: a flag on
`code_type2t`, or a derivation from the symbol id as in §50.1, or leaving this one
write legacy and saying why. That is the decision the next slice has to make, and it
is the same question `scope-clang-cpp-irep2.md` will need for `annotate_ctor_dtor_rtn_type`.

### 50.3 Method note: two readings came from a stale binary

The first two measurements of this slice said 6 of 1 061 and were worthless. The
build had failed -- `parent_class_id` was still used by the multi-TU vptr-init
fallback below the line that declared it -- and the failure was invisible because
the build command piped ninja through `grep -E 'error:|warning: unused' | head -5`,
which filled all five lines with LLVM header warnings. `ctest` then ran the previous
binary and reported the baseline.

Check ninja's exit status, not a filtered tail of its output. The bisect that
followed -- reverting only the `migrate_type` call -- is what separated the clean
part of the slice from the broken one, and it is the only reason §50.2's cause is
attributed correctly.

## 51. An adjust-pass value write that still cannot move, and the hole it was hiding (2026-09-15)

§49.1 concluded that converter-time value writes are bounded by the namespace and
that "the adjust passes are not bounded this way". The first adjust-pass value write
tried says the second half of that is too strong.

### 51.1 The attempt

`clang_cpp_adjust::gen_implicit_union_copy_move_constructor` builds the body of an
implicit union copy or move constructor and ends with
`symbol.set_value(std::move(value))`. Converting it to `migrate_expr` leaves
`regression/esbmc-cpp/cpp` at **6 of 1 061** -- its baseline -- and is nevertheless
**wrong**. A twelve-line program shows it:

```cpp
union U { int i; float f; };
int main() { U a; a.i = 7; U b = a; assert(b.i == 7); }
```

`VERIFICATION SUCCESSFUL` before, `VERIFICATION FAILED` after. The GOTO body says
why:

```
legacy:  ASSIGN *this = *U::ref;
IREP2:   ASSIGN *U#&1#0 = *U#&1#0;
```

Both operands collapse onto one symbol. The body is built from the argument
identifiers `this` and `U::ref`, and neither is a symbol-table id: an implicit
constructor gets no argument symbols. Legacy does not care -- the name is just a
name -- but `migrate_expr` resolves a symbol through
`migrate_namespace_lookup`, and both unresolvable names fall back to the enclosing
function symbol, producing a self-assignment that silently drops the copy.

So the bound is not "converter versus adjust". It is whether every symbol the
expression names exists in the symbol table. Closing this one means giving the
implicit constructor real argument symbols, the shape
`add_thunk_method_arguments` already uses (`<function>::<base_name>`), and only then
migrating the body.

### 51.2 The hole: the whole path had no test

The label was 6 before and after, because **nothing in the suite constructed a union
from another union**. There is no `*union*` directory under
`regression/esbmc-cpp/cpp` at all, and a probe on the path recorded zero
observations across it -- while the program above reaches it twice, once for the copy
constructor and once for the move constructor.

That is the part worth landing now:
`regression/esbmc-cpp/cpp/github_4715_union_implicit_copy_ctor{,_fail}`. The
SUCCESSFUL half is the gate -- it fails under the conversion above. The FAILED half
does not distinguish the mutant, since a corrupted copy leaves the assertion false
either way; it is there to pin that the assertion is generated and reached, which is
what makes the passing half meaningful.

### 51.3 The ctor/dtor pseudo return type is a design-level item, not a slice

§50.2 left `clang_cpp_convert.cpp:3160` blocked on `migrate_type` mapping the
`constructor` and `destructor` return-type ids to `void`. Censusing the readers
before planning a fix: `clang_cpp_adjust_code_gen.cpp:61,62`,
`clang_cpp_adjust_expr.cpp:25,266,395`, `goto-programs/destructor.cpp:40`, and the
writer at `clang_cpp_convert.cpp:3563-3564`. One of those is outside the frontend
entirely.

So retiring the encoding is not a one-write slice, and "is this function a
constructor" is a property of the function rather than of its type -- which is why
the legacy form parks it in the return type. The options are a flag on the symbol, a
derivation from the symbol id, or leaving the encoding and this one write legacy with
the reason stated. It wants deciding before more of `annotate_class_method` moves.

## 52. The real bound on migrating a body: the namespace the pass is not pointed at (2026-09-15)

§51.1 blamed the implicit union constructor's missing argument symbols for the
self-assignment its migrated body became. That was wrong, and applying the two
candidate patches one at a time is what showed it.

### 52.1 What the instrument said

Declaring the two parameters as real symbols -- `<function>::this` and
`<function>::ref`, the shape `add_thunk_method_arguments` uses -- did **not** fix it.
Instrumenting the lookup at the point of use explains why:

```
PROBE_ARG id=c:@U@U@F@U#&1$@U@U#::this found_in_context=1 found_in_migrate_ns=0
PROBE_ARG id=c:@U@U@F@U#&1$@U@U#::ref  found_in_context=1 found_in_migrate_ns=0
```

The symbols are in the context the pass writes to and invisible through
`migrate_namespace_lookup`, which still points at what `language_ui` installed. A
miss there does not fail loudly: `sym_name_to_symbol` (`migrate.cpp:715`) treats an
unresolvable name as an SSA-renamed one and parses it for `?`, `!`, `&` and `#`. A
clang USR contains `#` and `&`, so the id is truncated at the first `&` -- and both
of this body's operands truncate to the same prefix, which is the self-assignment.

### 52.2 The fix is the one the IREP2 adjust pass already documents

`clang_c_adjust_irep2.cpp:20-27` has this exact comment and the exact fix:
`std::exchange(migrate_namespace_lookup, &ns)` around the walk. The legacy C++
adjust pass never did it. With the exchange in place the body migrates correctly --
`ASSIGN *this = *U::ref`, `VERIFICATION SUCCESSFUL` -- and the argument-symbol patch
turns out to be unnecessary and is not part of this change.

So the bound is not "converter versus adjust" (§49.1) and not "the symbols do not
exist" (§51.1). It is **whether the pass doing the migrating has pointed
`migrate_namespace_lookup` at its own context**. Any pass that writes an IREP2 value
must do that first, and the failure mode when it does not is silent name mangling
rather than an error.

### 52.3 Why this took three sections to get right

Each earlier reading was consistent with the evidence available and wrong:

- §49.1 measured a converter-time value write failing and generalised "before
  `c_link` the symbols are absent" into a converter/adjust distinction.
- §51.1 measured an adjust-time value write failing, found the identifiers were not
  symbol-table ids, and stopped there.
- §52.1 measured the lookup itself and found the namespace, not the symbols.

The step that separated them was applying the two candidate patches **one at a
time** -- the repo's own rule -- rather than together. Applied together they pass,
and the argument-symbol half would have shipped as though it were load-bearing.

## 53. §52's precondition made a property of the pass (2026-09-15)

§52 fixed one call site. The precondition it found is not site-specific: any pass
that migrates an expression has to point `migrate_namespace_lookup` at its own
context first, and a pass that forgets gets silent name mangling rather than an
error. So the exchange moves up to `clang_c_adjust::adjust()`, which both the C and
C++ legacy adjust passes run through, and the per-site version in §52 goes away.

Measured on the shared entry point, not just the C++ one: `regression/esbmc` is 2 of
2 293 -- the two THOROUGH tests that pass when re-run serially -- and
`regression/esbmc-cpp/cpp` stays at 6.

### 53.1 The vptr-init body moves too

With the precondition holding for the pass, `gen_vptr_initializations` stores the
constructor body it rewrites IREP2-side. Two things had to be checked rather than
assumed:

`need_vptr_init` is the flag that pass consumes, and `migrate_expr` carries nothing
like it -- but the write being converted is the one that *clears* it, and absent
reads as false, so dropping it is what the line already meant.

The body is the whole constructor, so it can contain a `new` whose initialiser is a
constructor call, and that `constructor` flag is read after adjust
(`goto-programs/builtin_functions.cpp:679`). `migrate_expr` does not carry it
either. A probe with a nondet field value -- so the claim cannot be folded away --
verifies: `PASSED ... assertion b->get() == v`. Landed as
`regression/esbmc-cpp/cpp/github_4715_vptr_init_body_irep2{,_fail}`; both halves fail
if the conversion is applied without the namespace fix, which is the combination
this slice is.

### 53.2 Two C++ frontend value writes remain, both converter-time

`clang_cpp_convert.cpp:3189` (the `need_vptr_init` flag being *set*) and the vtable
variable's initialiser (§49.1). Both are converter-time, so §52's precondition is
necessary but not sufficient there: the converter is mid-population, and the
namespace can only see what it has already added. Whether pointing it at the
converter's own context is enough for those two is the next thing to measure.

## 54. §49.1's blocker was the same precondition (2026-09-15)

The vtable variable's initialiser -- the write §49.1 measured SIGSEGVing
`pmr_memory_resource` and concluded was bounded by conversion order -- converts
cleanly once `migrate_namespace_lookup` points at the context being built.
`regression/esbmc-cpp/cpp` is 6 of 1 065, the rest of the `esbmc-cpp` tree 2 097 of
2 097, the unit suite 875 of 875.

So §49.1's "converter-time value writes cannot be migrated eagerly" was the right
observation with the wrong cause, and the exchange belongs at the site until someone
decides where the converter's own entry point is. `clang_c_convert.cpp:2338-2344`
already carried a TODO saying a related improvement "would require the
migrate_namespace_lookup to be setup correctly"; this is that setup, for one write.

### 54.1 An unexplained rendering change, recorded rather than waved past

Comparing `--symbol-table-only` before §53 and after, every vptr-init statement
renders its `this` unqualified where it used to carry the function prefix:

```
- ~A(&c:@S@B@F@~B#this->@base@tag-A)
+ ~A(&this->@base@tag-A)
```

What is measured: no verdict moves, across `esbmc-cpp/cpp` (1 065), the rest of
`esbmc-cpp` (2 097), `regression/esbmc` (2 293) and the unit suite; and
`vptr_cdtor_dispatch`, whose whole point is that a virtual call during destruction
resolves to the declaring class's override, still passes -- which it could not if
`this` were bound to the wrong object.

What is **not** explained: why the name shortens. `sym_name_to_symbol`
(`migrate.cpp:715-830`) should return the full id whether the lookup hits (level0,
name = the id) or misses (level2_global, name = the id), since `c:@S@B@F@~B#this`
contains no `&` for `end_of_name_pos` to cut at. Reading the function did not settle
it and neither did the verdicts, so it is written down as an open question rather
than a conclusion.

No `test.desc` in the tree regexes a vptr-init line or a qualified `#this`, which is
why the change is invisible to the suite -- and why it is worth a reader's attention:
ESBMC's printed output is an interface.

## 55. The renaming parser claims C++ symbol ids, and §54.1's open question (2026-09-15)

§52 made the union constructor's body migrate by pointing
`migrate_namespace_lookup` at the right context. That was the right fix for that
site and it left the underlying defect in place: what `sym_name_to_symbol` does with
an id it cannot resolve.

### 55.1 Two ids, measured out of the frontend

A unit case migrates two real C++ ids through a namespace that does not contain
them:

| id | before | after |
|---|---|---|
| `c:@S@B@F@~B#this` | `level2_global`, whole name kept, and `migrate_expr_back` returns `c:@S@B@F@~B#this&0#0` | `level0`, round-trips unchanged |
| `c:@U@U@F@U#&1$@U@U#::ref` | truncated to `c:@U@U@F@U#` | `level0`, whole name |

The first corrupts the id on the way back; the second is §52's collapse, since every
id sharing that prefix becomes the same symbol. Both are silent.

The discriminator is in the shape a renamed name actually has: the node counter is
spelled between `&` and `#`, so `&` comes first. A clang USR has them the other way
round -- it is full of `#`, and a reference parameter's mangling contains `&` -- or
has no `&` at all. `sym_name_to_symbol` now requires `&` before `#` before claiming
a name as `level2_global`, and otherwise returns `level0` with the whole name: not
renamed, just not shown to this namespace.

`migrate.cpp`'s own comment already said a miss is "ordinary while a context is
still being built", so the fallback has to be lossless. Pointing the namespace
correctly (§52, §53, §54) is still worth doing -- a hit carries the symbol-table type
-- but a miss no longer changes the name.

### 55.2 §54.1 closed: the printer, not the binding

The `this` shortening §54.1 could not explain is a display difference. The parameter
symbol's entry reads

```
Symbol......: c:@S@A@F@~A#this
Base name...: this
```

and after migration the expression resolves well enough for the printer to use the
base name, where the unmigrated body left it printing the raw identifier. Nothing
about which object `this` denotes changes, which is what the unchanged verdicts and
`vptr_cdtor_dispatch` were already saying. Recorded here because §54.1 promised an
answer, and because the same shape -- output that improves and therefore differs --
is what a `test.desc` regex would trip over.

## 56. The vtable builder is out of non-IREP2 symbol writes (2026-09-15)

The two thunk bodies were the last ones left in `clang_cpp_convert_vft.cpp`, and with
§53's precondition available they need nothing else: the exchange goes around the
dispatch in `add_thunk_method_body`, and both arms store `migrate_expr`'s result.

`regression/esbmc-cpp/cpp` is 6 of 1 065, the rest of the `esbmc-cpp` tree 2 097 of
2 097, the unit suite 876 of 876.

The marker that had to survive is `#base_to_derived`, set on the `this` typecast and
read by `adjust_base_to_derived` after the converter. `typecast2t` reflects it
(`irep2_expr.h:726`), and the GOTO dump confirms the adjustment is still applied
rather than merely that the suite is green:

```
tag-B::thunk::to::c:@S@C@F@b#:
  FUNCTION_CALL: return_value$_b$1 = b(this == 0 ? 0 : (C *)((signed char *)this - 8))
```

The `- 8` is the second base's displacement; without the marker the thunk would call
`C::b` on an unadjusted `this`.

### 56.1 What B-2 leaves in the C++ frontend, and why each is stuck

The grep reports 12 sites in `src/clang-cpp-frontend`; seven are false positives that
already write IREP2 (`migrate_type(...)`, a migrated `expr2tc`, a `type2tc` taken
straight off a `code_type2t`), which is the same spelling-not-type property the bar
has had since §39. Three real ones remain, each waiting on a decision rather than on
work:

| site | blocked on |
|---|---|
| `clang_cpp_convert.cpp:3156` | the `constructor`/`destructor` pseudo return type (§50.2, §51.3) |
| `clang_cpp_convert.cpp:3185` | `need_vptr_init`, *set* here and consumed in the adjuster, carried by nothing |
| `clang_cpp_adjust_expr.cpp:85` | `exception_specificationt::types_attribute()` on a code type (§49) |

Two of the three are markers on a code type, which is the same shape §44 and §46
solved by adding an unreflected field. Whether that is right here is exactly the
question §51.3 poses for the ctor/dtor encoding: a constructor-ness and a
vptr-init-needed flag are properties of the *function*, not of its type, so the field
would be carrying a thing that does not belong to the type it rides on.

### 56.2 A dead condition left in place, deliberately

`add_thunk_method_body` still tests `return_type().id() != "destructor"`. Since §44
made the thunk's type IREP2, `get_type()` derives it through `migrate_type_back`, and
`migrate_type` maps the `destructor` pseudo-type to `empty` (`migrate.cpp:406`), so
the second test can never add anything to the first. Removing it is a branch removal
and owes a C-Dead proof; it is recorded here rather than done in passing, and it
disappears on its own if §51.3 retires the encoding.

## 57. Four phases, four walls, one question (2026-09-15)

Phases 6, 7, 8 and 9 have each been driven until they stopped, by the same method:
convert every symbol-table write of one kind, measure the whole suite, bisect the
failures, keep what stays green, and record what the residue is made of. The four
residues turn out to be the same thing seen four ways, which is worth stating in one
place rather than leaving in four scope documents.

### 57.1 What each phase's residue is

| phase | what blocks its remaining writes | evidence |
|---|---|---|
| 6 (clang-c) | `restrict`, `volatile`, alignment, packing -- C type qualifiers and layout | `scope-clang-c-irep2.md` §145: all 21 type writes fail 620 of 2 293; the failing tests are the `restrict_*`, `volatile_*` and `github_7707-*` families |
| 7 (clang-cpp) | the `constructor`/`destructor` pseudo return type, `need_vptr_init`, a code type's exception specification | §50.2, §51.3, §56.1 |
| 8 (solidity) | eleven `#sol_*` attributes, of which `#sol_type` has 60 writes and 51 reads | `scope-solidity-irep2.md` §7.1, §13.1: all 23 type writes fail 151 of 525, and over 6 000 reads are in a class the IREP2 shape cannot separate |
| 9 (python) | `#cpp_type`, via a predicate asking whether an 8-bit bitvector is a character | `scope-python-irep2.md` §8: seven conversion sites branch on it |

Every row is the same sentence: **what the frontend needs to say about a type is wider
than what `type2t` models**, and today the difference is parked in attributes on the
legacy `typet` that `migrate_type` drops.

### 57.2 What is not a wall, and was mistaken for one three times

Three other causes were found and closed, and none of them is about the type system:

- the namespace the migrating pass was not pointed at (§52, §53) -- fixed, and it
  unblocked §49.1's blocker after all (§54);
- a symbol that does not exist yet, which freezes a wrong type into a migrated body
  (`scope-python-irep2.md` §6.1);
- the cost of eagerness: migrating every symbol's value where the lazy path migrated
  only what was asked for (`scope-clang-c-irep2.md` §146).

The second and third mean two classes of write **must stay legacy** and counting them as
debt is a mistake B-2's spelling-based count invites: a converter-time body, and a
write that runs once per symbol.

### 57.3 The question, and why it is not a measurement

100% IREP2 in the frontends requires deciding what happens to the type information
`type2t` does not model. The options, in the order they cost:

1. **Accept it.** Frontend symbol types stay legacy where they carry language-level
   meaning; B-2 is redefined to exclude them and the bar records why. Cheapest, and
   leaves the seam permanently.
2. **Widen `type2t`.** A qualifier set, a Solidity kind, a character flag. This is what
   the closed type system exists to prevent, and four languages asking for four
   extensions is the argument against it.
3. **Move the meaning out of the type.** Each frontend keeps its language-level facts in
   its own structures, keyed by something that survives migration -- a symbol id where
   the reader has one (`scope-solidity-irep2.md` §10), the AST where it is still in scope
   (§11 there), or derived from what IREP2 already holds (§8 there, §47 and §50 here).
   Honest, and the largest refactor of the three.

Options 1 and 3 are not exclusive: the derivations already landed took `#sol_contract`,
`#member_name`, `#sol_state_var`, `#sol_name` and the vtable readers' three attributes
off the table, and three write-only attributes were deleted outright. What is left after
that is the genuinely irreducible part, and it is small enough to enumerate -- which is
what §57.1 does.

This is a design decision, not a measurement, and the measuring is done.
## 40. Probing the hop-off flags for what their corpora miss (2026-09-14)

A hop-off flag's divergence count is only as good as the inputs it is measured
over. `scope-clang-c-irep2.md` §143 probed 22 constructs chosen for being
unlikely to appear in the 112 tests that use `--clang-c-irep2-adjust-only`, and
found one real defect (§144). This section records the next two batches and what
they say about the two frontends that have a flag.

### 40.1 clang-c: 15 more constructs, all agreeing

Nested designated initialisers over an array of structs, a flexible array
member, `__builtin_offsetof`, a pointer to an array, a round trip through
`long`, `const`/`volatile` assignment, a compound assignment mixing `int` and
`double`, pointer increment, a mixed-arithmetic conditional, `switch` on an
enum, a bitfield inside a union, a struct return, whole-struct assignment, a call
through a function-pointer struct member, and a variadic struct argument.

All 15 agree, which puts the clang-c probe total at 37 of 38 over three batches.
The one failure was §144's.

### 40.2 python: every program diverges, at one site

Twelve python probes -- mixed arithmetic, floor division and modulo, augmented
assignment, boolean operators, `while`, `for ... range`, list append and
indexing, a class with an attribute and a method, unary minus, a comparison
chain, a nested function, float comparison -- **all diverge** under
`--python-irep2-adjust-only`, and each by exactly 64 lines.

That constant is the tell: it is one site, not twelve defects. Every diff line is
inside the operational model `src/python-frontend/models/nondet.py` at the
`list[str]` literal on line 283, and every one has the same shape:

```
- FUNCTION_CALL: list_push(..., &...$list_elem$281, ...)
+ FUNCTION_CALL: list_push(..., &...$list_elem$281[0], ...)
```

So the model is pulled in by every python program, and one argument in it is
spelled `&a` on the default path and `&a[0]` under the flag.

### 40.3 Which side is the outlier, measured

The C frontend settles it. `sink(&buf)` and `sink(buf)` for a `char buf[4]` both
emit `sink((void *)(&buf[0]))`, and they do so identically with and without
`--clang-c-irep2-adjust-only`. The C path always decays, and agrees with itself.

So the IREP2 python pass produces what the C frontend produces, and the *legacy*
python pass is the one that skips the decay. It is not `restore_array_lvalue`
either -- that undo exists in `clang_c_adjust` but is gated to
`__ESBMC_assigns_impl` (#7010), so it cannot reach a `list_push` argument.

### 40.4 The Phase 9 question, answered

§40.3 first left this as a judgement about whether a model relies on receiving a
pointer-to-array. It does not, and three measurements settle it:

- `__ESBMC_list_push`'s parameter is `const void *value`
  (`src/c2goto/library/python/list.c:190`), and it copies `type_size` bytes from
  it. `&a` and `&a[0]` are the same address, so the callee cannot tell them apart.
- No operational model under `src/c2goto/library/python/` declares a
  pointer-to-array parameter at all.
- All 12 probes give the same verdict with the flag and without it.

So the IREP2 python pass is sound here, and the row is a **legacy inconsistency
rather than a porting gap**: the default python path skips a decay its own C
frontend always performs. The consequence for the phase is that this row should
not be counted against the IREP2 pass when the python flag's divergence is
measured -- it is one site, address-equivalent, verdict-neutral, and the flag-on
side is the one that matches C.

Changing the default path to match is still a behaviour change for every python
program, so it stays its own PR; what is no longer open is which side is right.

The 49 tests using the python flag all pass, before and after this measurement.
They assert verdicts, and the divergence changes none -- which is exactly why it
took a probe to see it.

## 41. The python flag's divergence, filtered down to two known rows

§40.2 found every python probe diverging and traced it to one model site. With
that site filtered out, the same 12 probes show **zero** user-program divergence,
so a second batch went after harder constructs: dict, tuple unpacking, string
indexing, `try`/`except`/`raise`, a module global, default arguments, a list
comprehension, inheritance with an override, simultaneous swap, `for`/`else`,
`abs`/`max`/`min`, and nested loops with `continue`.

Ten of the twelve agree. The two that do not are both already-known rows, and
neither is an unported arm:

| Probe | Shape | Status |
|---|---|---|
| `u01_dict` | `&a` against `&a[0]` on a `list_push` argument | §40.2/§40.4 -- address-equivalent, and the *legacy* side is the outlier |
| `u01_dict`, `u03_string` | `(signed int)((signed char)x) == ...` against `(signed char)x == ...` | deliberate: `python_adjust.cpp` mirrors the usual arithmetic conversions only for shapes the SMT layer cannot encode |

The second is worth quoting rather than re-deriving, because the code already
says it: running `gen_typecast_arithmetic` on every relational node "was tried and
rejected ... because it diverges corpus-wide from clang's promotions over the OM
bodies", and the gate that replaced it admits a signedness mismatch and a
float/integer mix while "a same-signedness width promotion (char vs int) is
encodable and stays untouched". That is exactly the shape these two probes hit.

### 41.1 What that means for Phase 9

Twenty-four probes over two batches reduce to two characterised rows. Neither is
a gap in the IREP2 pass: one is a legacy inconsistency (§40.4) and the other is a
deliberate non-mirror with a prior failed attempt behind it. So the python flag's
remaining divergence is a pair of *decisions*, not a backlog of porting work --
and the next python step is to settle them, not to look for more gaps.

Recorded because a raw diff count says the opposite. Every python program diverges
under the flag, at 64 lines plus a handful more for a dict or a string, and none
of it is an unported arm.

## 42. Phase 8 is not an adjust-pass phase (2026-09-14)

§1's four bars are written per frontend, which reads as five comparable jobs.
Measuring solidity shows one of them is a different shape, and it changes what
Phase 8 costs.

| | B-1 legacy type mentions | B-2 non-IREP2 symbol writes | IREP2 nodes built | LOC | Owns an adjust pass |
|---|---|---|---|---|---|
| jimple | 97 | 7, all false positives | many | 3 259 | no |
| clang-c | 1 147 | 34, 33 real | some | 17 595 | yes |
| solidity | 1 420 | **100, all real** | **0** | 23 599 | **no** |

`grep -c '2tc('` over every `.cpp` in `src/solidity-frontend` is zero: the
frontend constructs no IREP2 node anywhere, so all 100 symbol-table writes are
genuinely legacy. And it owns no adjust pass -- `solidity_language.cpp:370`
instantiates `clang_cpp_adjust`, the C++ one.

### 42.1 What that means

Phase 8 has no adjust pass to port. Its hop-off is Phase 7's pass measured over
Solidity input, which is what PR #7753 wires up -- so Phase 8 inherits its metric
rather than building one, and the arms it would otherwise have to write are
already Phase 7's work.

What is left for Phase 8 alone is the converter: 1 420 mentions, concentrated in
`solidity_convert_call.cpp` (306), `solidity_convert_expr.cpp` (219) and
`solidity_convert.h` (216). That is the same shape as clang-c's remainder (§139.1),
where `clang_c_convert.cpp`'s 389 are also deliberately last.

Two consequences for the phase list in §"Phases 5-9":

- Solidity cannot reach B-3 or B-4 ahead of clang-cpp, because it does not own the
  pass those bars are about. Sequencing it after Phase 7 is not a preference; it
  is a dependency.
- Its B-1 is the largest of the three measured so far, and every mention is
  converter-side. A frontend that builds zero IREP2 nodes has no partial state to
  preserve, so the converter work can be sliced by construct without the
  round-trip gates the other phases needed.

jimple owns no adjust pass either and reached B-2 regardless (§35), which is the
evidence that the converter half is separable.

## 43. All five frontends, measured and normalised (2026-09-14)

§2's table is from 2026-08 and counts only legacy type mentions. §139 and §42
re-measured clang-c and solidity; this completes the set, adds the two columns
that change how the numbers read, and normalises by size as §2 asked for and
nobody had.

| Frontend | B-1 mentions | B-2 writes | IREP2 nodes built | LOC | B-1 per KLOC | Owns an adjust pass |
|---|---|---|---|---|---|---|
| jimple | 97 | 7, all false positives | 3 | 3 428 | **28** | no |
| clang-cpp | 639 | 16 | 8 | 8 011 | 80 | yes |
| clang-c | 1 147 | 34, 33 real | 143 | 17 595 | 65 | yes |
| solidity | 1 420 | 100, all real | 0 | 23 599 | 60 | no |
| python | 6 457 | 106 | 84 | 92 366 | 70 | yes |

### 43.1 What the normalisation says

jimple is the only frontend whose expression and statement migrations are
complete (`scope-jimple-irep2.md` §39), and it sits at **28 mentions per KLOC**
against 60-80 for the other four. So the residue a finished frontend carries is
roughly a third of an unstarted one's density, not zero -- and §1's "~0, modulo
enumerated boundary glue" is worth reading as that ratio rather than as a target
of zero. jimple's remaining 97 are the boundary: `jimple_type`'s two converters,
the class and method builders, and `jimple-language.cpp`'s module symbols.

The four unfinished ones sit within 20 of each other per KLOC, which is the
useful negative result: there is no frontend where the legacy density is
anomalous, so the ordering in §"Phases 5-9" cannot be improved by picking the
"most legacy" one first. Absolute size is what differs, and python is 5× the next
largest.

### 43.2 The two columns §2 did not have

**IREP2 nodes built** separates a frontend that has started from one that has
not, which a mention count cannot. solidity builds **zero** -- so it has no
partial state, and §42 draws the consequence. clang-cpp builds 8 against
clang-c's 143, which is the measured form of §2's remark that clang-c "has a
partial head start".

**Owns an adjust pass** is the column that reorders the work. Two frontends do
not: jimple reached B-2 without one, and solidity cannot reach B-3 or B-4 without
Phase 7 (§42.1). A phase list written per frontend hides that dependency; the
column makes it explicit.

## 58. The bars measured properly, and what that changes (2026-09-15)

Both bars are defined in §23 as greps, and across Phases 5-9 both were repeatedly found to
over-count. `scripts/irep2/bars.py` reports them with the false positives removed, so future
figures are comparable with each other rather than with whichever grep was typed that day.

```
frontend                 B-1 ln      B-1     B-1*      B-2   B-2*
clang-c-frontend           1147     1234     1200       34     27
clang-cpp-frontend          631      683      669       15      9
solidity-frontend          1414     1626     1588       98     91
python-frontend            6528     7156     6964      108     57
jimple-frontend              97      118       96       10      8
total                      9817    10817    10517      265    192
```

### 58.1 Three ways the quoted numbers differ from the bars' wording

**B-1 counts lines, not mentions.** Every figure this document has quoted comes from
`git grep -c`, which reports *matching lines*; the bar's wording is about legacy type
mentions. The two differ by 10% overall and by 28% in jimple, whose remaining mentions cluster
several to a line. Both columns are printed so a historical figure can still be reproduced --
the `B-1 ln` column matches every number this document has used.

**B-1 counts comments.** 300 of the 10 817 mentions are inside `//` and `/* */` blocks, much
of it this migration's own documentation: explaining why a `typet` is still there adds to the
count of `typet`s still there.

**B-2 counts the argument's spelling.** This is the one that mattered most in practice. Of 265
reported symbol-table writes, **73 already write IREP2** -- `set_type(migrate_type(t))`, a
`*2tc` constructor, a `type2tc` variable. Per frontend the error is not uniform: python is
108 reported against 57 real (47% false), clang-cpp 15 against 9, solidity 98 against 91.
Every phase in this document hit that and each re-derived it by hand.

### 58.2 What the refined figures say about the plan

B-2's real total is 192, not 265. That is the number §57 should be read against: of it, the
type-system question (§57.1) accounts for the great majority, two classes of write must stay
legacy by design (§57.2), and what is left after those is small.

The refinement is syntactic and the script says so: it does not resolve types, so a write
passing an IREP2 value under an ordinary name still counts. `B-2*` is therefore an upper
bound -- a tighter one than the grep, and honest about which.

### 58.3 Sharpened, and validated against two hand audits

The first version counted a *bare name* as debt, which meant **every site this plan
converted stayed counted**: a conversion names its result `value2`, `body`, `values2`, and
the grep keeps matching. Three more shapes are now recognised -- a call to a method whose
name ends in `2t`/`2tc`, a name declared `expr2tc`/`type2tc` in the same file, and a field
of a name declared as a reference to a `*2t` node, since every field of one is IREP2 by
construction.

| frontend | B-2 | B-2* first cut | B-2* now |
|---|---|---|---|
| clang-c | 34 | 27 | 26 |
| clang-cpp | 15 | 9 | **3** |
| solidity | 98 | 91 | 91 |
| python | 108 | 57 | 54 |
| jimple | 10 | 8 | **3** |
| total | 265 | 192 | **177** |

The two frontends with a small enough residue to audit by hand both now agree with the
script exactly: clang-cpp's three are §56.1's three (the ctor/dtor pseudo return type,
`need_vptr_init`, the exception specification) and jimple's three are §48's three (the
`width` attribute and two body writes). That agreement is the reason to trust the other
three rows.

`--list` prints the sites it counted, so a disagreement is checkable rather than arguable.

## 59. Phase 6's residue audited, and the third frontend to agree (2026-09-15)

§58.3 trusted the three unaudited rows because the two audited ones agreed with the script.
clang-c is now the third audited row: `scope-clang-c-irep2.md` §147 classifies each of its
26 sites, six of which converted.

```
frontend                 B-1 ln      B-1     B-1*      B-2   B-2*
clang-c-frontend           1139     1226     1191       33     20
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1414     1626     1588       98     91
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9809    10809    10508      264    171
```

The audit also found four measurement defects in the script. Three had the same effect
§58.3 describes -- a converted site going on counting, four rows between them -- and the
fourth made `--list` name a line that does not hold the write, in 10 of the 171 rows.
`scope-clang-c-irep2.md` §147.3 has them individually. Running the corrected script over
the pre-audit source reproduces §58.3's 26 and 177 exactly, so none of the four moves a
baseline, and `scripts/irep2/test_bars.py` now pins all four: the bar is quoted in this
document, so a script that over-counts silently is the one failure mode reading the table
cannot catch.

The audit's most consequential finding was not in the script or in the residue. Converting
`declare_argc_argv` made it abort on `int main_loop(int, int)`, because both its call sites
gate on a *prefix* of `main` and the IREP2 constructors validate where the legacy builders
returned a nil type -- §147.5. The conversion's output was byte-identical on every `main`
shape and still wrong, because the inputs the function receives are wider than its contract
claimed. For the remaining 171 that is a second question to ask of each site, alongside
§57's: not only whether it produces the same thing, but on what it runs at all.

The residue itself splits the way §57 predicts and then some. Twelve of clang-c's twenty
are converter-time writes handing on what a legacy builder produced, six are
read-modify-write inside the legacy adjuster and go when it does, and two are §57.1's
question in Phase 6's dialect: an incompleteness flag and a padding algorithm, neither of
which `type2t` has a place for. So in the row audited here, the part that needs a
decision rather than a conversion is 2 of 20 -- smaller again than §58.2 suggested, though
the proportion does not carry over: clang-cpp's three are all §56.1's design questions.

## 60. A write classified by what it looked like (2026-09-15)

§59 counted 20 for clang-c and named two of them design questions. One was not a question.
`clang_c_convert.cpp` cleared `#incomplete` on a record's type part-way through converting
it, which §147.2 filed under "what `type2t` does not model" because the thing being written
was an irep attribute. It was a recursion sentinel; it had been disabled in March 2025 by
the fix for #2323, which added a second conjunct to the guard so the re-entrant arrival it
was blocking would fall through. Nobody removed what the sentinel had been guarding with.

Deleted, with the exhaustive state argument in `scope-clang-c-irep2.md` §148.3.1: for a
struct or a class the guard falls through either way, and the one state where the two differ
needs a union, which cannot be a base class or a lambda closure type -- the only two
unguarded edges into an open window. The completeness check it preceded is load-bearing and
stays; removing that one takes `esbmc-cpp/cpp` from 225 s to over 560 s.

```
frontend                 B-1 ln      B-1     B-1*      B-2   B-2*
clang-c-frontend           1137     1224     1189       32     19
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1414     1626     1588       98     91
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9807    10807    10506      263    170
```

Reproduce with `python3 scripts/irep2/bars.py`.

§148.1 also closes the audit §59 opened. The migration has added nine validating IREP2
casts across all five frontends; seven were `declare_argc_argv`, and the two in the vtable
builder hold because each reads a symbol its own caller created three lines earlier.

Two lessons, and the second is the one worth carrying. B-2 counts writes by their
*argument*, so a write is classified by what it hands over, and this one was classified by
that and by the type system it appeared to need; neither told anyone what it was for. Of
the 170 left, the ones blocked on a legacy builder are genuinely blocked, and the ones that
exist to mark state during construction are not -- nothing in the census distinguishes
them. And twice now a claim in these documents has been refuted by widening the measured
set rather than by a better argument: §147.3's 26 sites needed the script's own false
positives removed, and §148.3's first draft claimed 0 re-entries from a corpus glob that
had quietly dropped every suite nested one level deeper. The real figure is 7 of 8 682.

## 61. Phase 8's first ten, and a third reader of a symbol's value (2026-09-15)

§60 said a site that exists to mark state during construction is not blocked on anything,
and that nothing in the census distinguishes it from one that is. Phase 8's first ten are
that shape -- a local symbol's value written and then pushed onto the `code_declt` beside
it -- and they are **not** dead. `mark_decl_as_non_det` (`mark_decl_as_non_det.cpp:31`)
reads the symbol's value as its oracle for "was this declaration initialised", so removing
the write inserts `ASSIGN sym = NONDET(...)` ahead of the real initialiser. The store is
immediately overwritten, which is why deleting all ten still passes 525 of 525 -- the suite
cannot see it and `--goto-functions-only` can.

So they are converted rather than deleted, and the conversion is GOTO-identical across all
515 measurable programs in `regression/esbmc-solidity` (501 distinct hashes, so the
comparison has content). `scope-solidity-irep2.md` §14.4 has the three-reader table this
turns on: `convert_decl` takes a local's initialiser from the decl operand,
`static_lifetime_init` reads a static's symbol value, and `mark_decl_as_non_det` reads a
local's value for its nil-ness. A frontend must satisfy all three, which is why
`clang_c_convert.cpp:655-660` writes both channels for every initialised C local.

```
frontend                 B-1 ln      B-1     B-1*      B-2   B-2*
clang-c-frontend           1137     1224     1189       32     19
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1413     1625     1587       98     81
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9806    10806    10505      263    160
```

Reproduce with `python3 scripts/irep2/bars.py`.

This retracts, rather than refines, the discriminator §60 was reaching for. "Delete a
candidate group and run the suite" cannot sort live writes from dead ones when deleting a
live one leaves a dead store, and that is the normal case here. The replacement is not a
sweep but a rule: a duplicated initialiser is read for its content when the symbol is
`static_lifetime` and for its nil-ness when it is not, so the whole family is live and the
family is convertible -- with the caveat in §14.4 that a static one emits its value into
`__ESBMC_main`, where what the migrate seam drops is rendered rather than ignored. That is better news for the remaining 160 than a deletion
sweep, and it is the second time in three ticks that a residue classified by what a write
*looked* like turned out to be classified wrongly.

## 62. The static case measured, and a fourth reader (2026-09-15)

§61 converted ten writes and flagged one thing it could not settle: a `static_lifetime`
symbol has its value's *content* emitted into `__ESBMC_main` by `init_variable`, so there the
display name the migrate seam drops is rendered rather than ignored. Settling it needed a
site reached by both kinds of symbol, and the obvious candidate was not one -- the
dynarray-state arm is reached by 6 of 515 programs and by no static symbol at all, so the
clean comparison it produced measured the case that was never in doubt. Counting every write
in `solidity_convert_decl.cpp` by flag found the site that does: `:718`, 845 runs, 12 static.

The answer splits. At `:718` the `--goto-functions-only` dump is identical for all 515
programs, so `init_variable` emits the same assignment. The `--symbol-table-only` dump is not:
12 programs render a state variable's address literal as `0x1F98...` instead of
`180374...` -- the same number, differently written, because `migrate_expr_back` rebuilds a
constant through `integer2binary` (`migrate.cpp:4408-4416`) and `a_hex_or_oct` does not cross
the seam. So `:718` is left for the change that carries the spelling, the §44
`argument_base_names` pattern, and the other sixteen sites land here with both artefacts
identical.

```
clang-c-frontend           1137     1224     1189       32     19
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1413     1625     1587       98     65
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9806    10806    10505      263    144
```

Reproduce with `python3 scripts/irep2/bars.py`.

§61's three-reader table needs a fourth row, and it is the row that makes attribute loss
observable: `solidity_convert_constructor.cpp:499` reads a state variable's value and
branches on `#zero_initializer` and, through `convert_type_expr`, on `#sol_type`,
`#sol_bytesn_size` and `#sol_array_size` -- none of which appears anywhere in `migrate.cpp`.
No program in the corpus shows a difference from it, but it is why the rest of Solidity's
writes cannot be swept: a value that reaches `:499` has to keep attributes `migrate_expr`
drops.

The habit worth keeping is the one that caught both of these. Three ticks running, the error
has not been a wrong argument but a measurement over the wrong set or the wrong artefact:
a glob that dropped nested suites, a capture piped to `/dev/null`, a site no static symbol
reaches, and a GOTO comparison that could not see a symbol table change. Instrument the site
and count before reading a green comparison as an answer, and compare more than one artefact.

## 63. The seam drops two things, and one of them is not cosmetic (2026-09-16)

§62 converted sixteen Solidity writes of the duplicated-initialiser shape and left the
seventeenth because it re-rendered a hex literal -- a difference §15.2 called cosmetic and
set aside. Taking the same shape to clang-c, where the corpus is 8 682 programs rather than
515, shows that was the wrong call twice over: the rendering loss is general, and there is a
second loss underneath it that changes the program.

`clang_c_convert.cpp:632` and `:659` are the two sites, and they split perfectly -- `:632`
runs 86 244 times and only ever on a `static_lifetime` symbol, `:659` 138 735 times and only
ever on a local -- so one diff exercises both readers of a symbol's value. Converting both:

- the normalised `--goto-functions-only` dump differs in **2 112 of 8 682** programs. In the
  inspected case a zero-initialised operational-model global becomes a nondeterministic
  temporary, because `std::cin`'s value is a C++ `sideeffect` with
  `statement: temporary_object` and the round trip drops its **empty operands list**. That is
  §46's empty-key defect from the other side: there, writing a key empty made two types
  unequal; here, dropping an empty key changes goto conversion.
- the `--symbol-table-only` dump differs in **3 892 of 8 682** with `:659` alone. `#cformat`
  (`irep.h:478`) holds a literal's source spelling, `c_expr2string.cpp:1120-1125` prefers it
  over deriving text from the type, and `grep -c cformat src/util/irep/migrate.cpp` is **0**.
  Solidity's hex address and clang-c's `1.000000e-1f` are one mechanism.

```
clang-c-frontend           1137     1224     1189       32     19
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1413     1625     1587       98     65
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9806    10806    10505      263    144
```

Reproduce with `python3 scripts/irep2/bars.py`.

So Phase 6 stays at 19 and nothing is converted here. What this tick produces instead is the
prerequisite for most of the 144 that remain: carry `#cformat` across the seam, the §44
`argument_base_names` pattern with two precedents already in this migration, and decide
whether `sideeffect2t` distinguishes an empty operand list from an absent one. 139 of the
144 are value writes or the types behind them, python and jimple write the same shapes, and
no amount of per-site auditing gets past either loss.

It is also the fourth tick in a row where the finding came from measuring more than I had
been: a wider corpus (8 682 against 515) and a second artefact (the GOTO, which §15 never
compared for the site it left behind). §15.2's "cosmetic" verdict survived exactly as long
as the evidence behind it was one frontend and one dump.

## 64. One prerequisite done, and the big one finally has a number (2026-09-16)

§63 named two things the value seam drops and called them the prerequisite for most of the
remaining 144 writes. The first is now carried: `constant_int2t` and `constant_floatbv2t`
hold an unreflected `cformat`, `migrate_expr` reads `#cformat` and `migrate_expr_back`
restores it when non-empty, and `unit/util/migrate.test.cpp` pins the round trip in both
directions, the absent-key case, and that spelling is no part of a constant's identity.

The acceptance measurement is the useful part. Re-running §63's comparison with the carry in
place, the symbol-table difference over the 8 682 C and C++ programs goes from 3 967 to
**3 428** -- so `#cformat` was worth 539 programs and §63 was wrong to imply it accounted for
3 892 of them. What the remaining 3 428 show is this:

```
- Value.......: (const unsigned char *)p1
+ Value.......: (unsigned char *)p1
```

`a_cmt_constant` is declared in `irep.h` and `grep -cE 'cmt_constant|#constant'
src/util/irep/migrate.cpp` returns 0. C qualifiers do not cross the seam, and that is
§57.1's type-system question -- the one §57.3 said the four phases had converged on without
ever putting a number to it. The number is **3 428 of 8 682 C and C++ programs**, for value
writes alone, which makes it larger than everything else outstanding in Phase 6 combined.

```
clang-c-frontend           1137     1224     1189       32     19
clang-cpp-frontend          631      683      669       15      3
solidity-frontend          1413     1625     1587       98     65
python-frontend            6528     7156     6964      108     54
jimple-frontend              97      118       96       10      3
total                      9806    10806    10505      263    144
```

Reproduce with `python3 scripts/irep2/bars.py`.

So the ordering for what is left is no longer a matter of taste. Of the three losses, only
the `sideeffect` empty-operands one changes the GOTO program (2 112 programs, and §63's
zero-initialised operational-model global becoming a nondeterministic temporary), so it goes
next despite being the smaller of the two remaining. The qualifier decision is bigger but it
is rendering, and it wants an answer about what `type2t` models rather than another
measurement -- it now has all the measurement it needs.

## 65. The blocker is one assertion, not three losses (2026-09-16)

§64 ordered the three things the value seam drops and said the `sideeffect` empty-operands
list should go next because it was the only one that changed the GOTO program. Measured, that
was wrong twice: the fix for it changes nothing, and what does change the GOTO is the
qualifier loss §64 had filed as rendering.

Adding the missing `exprt::operands()` call to `back_sideeffect_operands` and converting the
two clang-c sites still leaves **2 109 of 8 682** GOTO dumps differing, against 2 112 for the
conversions alone. So the empty list was the most visible difference in a printed value, not
the cause -- and it is not shipped, because a change whose effect cannot be stated should not
land. `scope-clang-c-irep2.md` §151.1 also records how the first attempt at that measurement
produced a meaningless 3 387 by moving three variables at once against a base that predated
all of them.

What actually happens is an abort:

```
esbmc: clang_c_adjust_expr.cpp:1081: clang_c_adjust::adjust_type(typet&):
  Assertion `sz % a == 0' failed.
```

`adjust_type`'s post-`add_padding` check is the one place in the frontend that compares an
IREP2-computed `type_byte_size` against a legacy-computed `alignment`. Converting a value
write makes the symbol's legacy type derived on demand, the derivation drops the C qualifiers
§64 measured at 3 428 programs, and a struct then reaches the check with a size and alignment
that disagree. `regression/csmith/csmith01` aborts with the conversions and passes without
them; 1 of 30 sampled differing programs aborts, the rest differ only in dump text.

So Phase 6's value writes have exactly one blocker and it is §57.1's type-system question --
no longer the largest of several measurements, but the only one, and with an abort behind it
instead of a rendering diff. Three ways out, and only the last is cheap to try: `type2t`
carries C qualifiers; or the frontends stop routing qualifier-bearing values through the seam;
or that assertion is wrong to compare an IREP2 size against a legacy alignment. The first is
the §44 unreflected-field pattern applied to types rather than constants, and it is the one
the other four phases have been waiting on since §57.

## 66. One question, two instances, and the cheap half is the one that aborts (2026-09-16)

§65 said Phase 6's value writes had a single blocker. Splitting the two sites shows it is one
question with two instances that want different answers, and that only one of them aborts.

Converting the local arm alone (`clang_c_convert.cpp:659`, 138 735 executions) does not abort
-- `regression/csmith/csmith01` exits 0 -- but still re-renders **3 378 of 8 682** symbol
tables, because a local's value prints its type and the `const` is gone. Converting the static
arm (`:632`, 86 244 executions) aborts `adjust_type`'s padding assertion, and the instrumented
failure names what is missing:

```
[PADQ] sz=11 a=4 align_attr=set packed=0 tag=struct S0 ncomp=4
```

An explicit `__attribute__((aligned(N)))`. `struct_type2t` carries `packed` but no alignment
field, and `grep -c '"alignment"' src/util/irep/migrate.cpp` is 0.

So §57.1 is two questions wearing one coat, and they do not have the same answer. An explicit
alignment is part of a type's identity -- two structs differing only in it are different types
-- so carrying it means a **reflected** field and a changed hash for every struct type. A
qualifier on a pointee changes how a value prints, not what it is, so it is the unreflected
shape §64 already used for `#cformat`. The half that aborts is the cheaper half to reason
about and the more expensive to implement; the half that only renders is the reverse.

`scope-clang-c-irep2.md` §152 has the table. Phase 6 stays at B-2\* 19, and what it is waiting
for is now specific enough to build rather than to flag.

## 67. IREP2 has no bitfield, and that is what aborts (2026-09-16)

§66 said the static arm wanted a reflected `alignment` field on `struct_type2t`. Carried it --
forward from `type.find("alignment")`, back through `thetype.add("alignment")` -- and the abort
is unchanged at exit 134. The fourth hypothesis on this question, refuted the same way as the
first three, by one build.

The cause is visible once the failing struct's components are dumped rather than reasoned
about, and it reduces to nine lines:

```c
struct S0 { signed int f0 : 26; unsigned int f1 : 9; unsigned int f2; };
struct S0 g = {1, 2, 3};
int main(void) { return g.f2 == 3 ? 0 : 1; }
```

`VERIFICATION SUCCESSFUL` on master, exit 134 with `clang_c_convert.cpp:632` converted. The
components come back as plain `signedbv` width 26 and `unsignedbv` width 9 -- the `c_bit_field`
wrapper that made them bitfields is gone, `add_padding` cannot pack them, and 83 bits becomes a
byte size of 11 against an alignment of 4.

`grep -n c_bit_field src/util/irep/migrate.cpp` returns a single comment line;
`grep -rn bit_field src/irep2/*.h` returns nothing. **IREP2 has no bitfield type.** So the
static arm is not blocked on an attribute at all -- it wants a new `type2t` kind, with a width,
a migration in both directions, and every switch over `type2t::type_ids` to answer for. That is
§57's widen-the-type-system option in its strongest form, and it is now the one thing standing
between Phase 6 and its last two value writes.

`scope-clang-c-irep2.md` §153 has the dump and the corrections it forces to §152. The pattern
across §63, §151, §152 and this section is one worth naming: each blamed the most visible
difference -- an empty operands list, an assertion mixing two representations, a missing
alignment attribute -- and each was refuted by the next measurement. What settled it was
dumping the object under test instead of diffing artefacts around it.

## 68. The local arm's cost, measured against the right base (2026-09-16)

§66 and §67 put clang-c's local value-write arm at 3 378 differing symbol tables and attributed
them to C qualifiers. Both were measured against a base predating the `#cformat` carry that is
now merged in this stack. Measured correctly -- HEAD against HEAD plus the one line -- the cost
is **3 341 of 8 682**, and the attribution was wrong: 2 571 of them are C++ programs whose
difference is the side-effect round trip, not a qualifier.

A C++ case differs in four ways, all from `back_sideeffect` (`migrate.cpp:3468`): it writes
`cmt_type` and `cmt_size` unconditionally, so a node that had neither gains `#type: empty` and
`#size: nil`; it drops the empty `operands` list §65 investigated; and it does not restore
`#location`, which the code explains is deliberate -- restoring it moves instruction columns on
126 of 131 sampled goto programs and so needs its own PR and an SV-COMP run
(`scope-clang-c-irep2.md` §136.3). Only the C remainder is the qualifier, as
`(const signed char *)src` losing its `const`.

So the arm is not blocked on widening `type2t` after all. Two of its three causes are ordinary
bugs in the back-migration -- stop writing empty comment keys, restore the empty operands list
-- and the third is already scheduled. That is a better position than §67 left it in, and it was
only visible once the comparison used a base from the same commit.

`scope-clang-c-irep2.md` §154.3 records the method rule this keeps violating: the base arm must
be built from the commit the change is applied to, and a residual must be characterised from a
sample drawn out of the differing set rather than picked. Five figures in this stack were wrong
for one of those two reasons.

## 69. Two fewer keys the seam invents, and the arm is waiting on §136.3 (2026-09-16)

§68 identified four shapes in a converted C++ value write's symbol-table difference, two of them
`back_sideeffect` writing `#type: empty` and `#size: nil` onto nodes that had neither. Those are
now written only when there is something to write, keyed off `ref2.alloctype` and `ref2.size`
rather than off the locals -- a first attempt guarded on `cmttype.is_not_nil()` and failed,
because a default-constructed `typet` has an empty id and `is_not_nil()` calls that present. A
unit case pins it and fails on the unguarded version.

The fix changes the printed symbol table of **2 059 of 8 682** programs on the default path, all
of them losing `* #size: nil`. Disclosed because that is a quarter of the corpus; safe because
comments are not compared by `irept::operator==`, both getters return nil either way, and no
`test.desc` mentions either key.

It does **not** help the value write it came from. Converting `clang_c_convert.cpp:659` costs
3 341 differing symbol tables without this fix and 3 343 with it -- unchanged. §68's sample
showed the empty keys because they were in the diff, not because they were the diff; the same
program also loses an empty `operands` list and a `#location`, and either alone keeps it
differing.

So the local arm is blocked behind `scope-clang-c-irep2.md` §136.3 -- the deliberate decision not
to restore a side effect's location, held for its own PR and an SV-COMP run because it moves
instruction columns on 126 of 131 sampled goto programs. Not behind the type system, which is
where §67 and §68 put it. The static arm remains blocked on IREP2 having no bitfield type.

```
:632 static   no bitfield type          needs a new type2t kind
:659 local    #location (§136.3)        scheduled, SV-COMP run attached
```

Phase 6 stays at B-2\* 19. Three ticks of measurement have moved the blocker from "the type
system" to two specific, named, already-documented items -- which is the useful outcome even
though the count did not move.

## 70. The location decision, taken (2026-09-16)

§136.3 of `scope-clang-c-irep2.md` measured what restoring a side effect's location costs and
deferred it; §69 established it is the one thing clang-c's local value write is waiting on. It is
done here, with the number the deferral asked for.

`back_sideeffect` restores the location when it is not nil, so a call's instruction carries the
call's column instead of the enclosing statement's. Measured over the 8 682 C and C++ programs
under `regression/`, both arms built from this branch: **8 283 change** -- 95% of the corpus,
where §136.3's stride-16 sample of one suite had suggested 96%.

Two tests pinned a column incidentally and both moved to the more precise one: `M_z = Foo(...)`
from column 3 to the call at 9, and `while (t--)` from the `while` at 3 to the decrement at 10.
Expectations updated; everything else at baseline.

This is the first change in this stack that alters what a user sees. Counterexamples and
witnesses now name the call's column, so it carries `needs-svcomp-run`: `parse_result()` in
`esbmc-wrapper.py` classifies tasks by matching ESBMC's output, and #7250 is the precedent for
changing output without checking it there. The wrapper reads verdict lines, not columns, so the
expectation is no effect -- an expectation, not a measurement, which is exactly why the roadmap
held this for a competition run rather than letting it ride along.

What it unblocks is measurable only once it lands: the local arm's 3 341 differing symbol tables,
whose C++ bulk §69 traced to this location and to the empty `operands` list.

## 71. The arm has four causes, not one (2026-09-16)

§70 restored the side-effect location, the last of the two shapes §68 blamed for clang-c's local
value write differing in 3 341 symbol tables. Measured on top of it: **3 348**. Three fixes across
four ticks and the figure has moved by seven programs.

A five-program sample drawn from the differing list -- rather than the single program §68
generalised from -- shows four independent causes:

```
> * #type: empty                       still added
< * operands:                          still dropped
< * constructor: N                     not previously identified
< (const unsigned char *) → (unsigned char *)
```

The first is a bug in §69's own guard, fixed here. `side_effect_function_call2tc` stores
`get_empty_type()` as its alloctype because empty, not nil, is what round-trips
(`migrate.cpp:533`), so guarding the `#type` write on `!is_nil_type` alone let it through for
every call -- which is exactly why §69 changed 2 059 programs and nothing about the arm. Guarding
on both removes it: 2 061 more symbol tables on the default path, suites at baseline, and a unit
case that fails on the nil-only guard.

The dropped `constructor` key is recorded and not explained. Four sections in a row have
explained a symptom and been refuted by the next measurement; this one stops at the observation.

What the pattern says is that the arm is not one loss with a tail but several strata at one seam,
and peeling them one per tick is the wrong shape of work. The two questions that would settle more
at once are both open since §57: a `bit_field2t` for the static arm (§67), and whether `type2t`
carries C qualifiers -- the fourth cause above, measured at 3 428 on its own in §64. The second is
the better next move: bigger share, known shape, three precedents, and no new type kind.

## 72. Four carries, 345 of 3 348, and a question about the criterion (2026-09-16)

§71 recommended carrying C qualifiers next, because §64 had measured them at 3 428 programs on
their own. Carried -- an unreflected `bool constant_qualified` on `unsignedbv_type2t` and
`signedbv_type2t`, restored only when set, with a unit section pinning that it is no part of the
type's identity -- and it removes **345** of the local arm's 3 348.

```
3 341  before any of it
3 343  empty comment keys guarded (§69)
3 348  side-effect location restored (§70)
3 003  const carried (§72)
```

Four correct, verified fixes; 10% of the difference; no floor in sight. The rest includes §71's
dropped empty `operands` list and its undiagnosed `constructor` key.

The useful thing this tick produced is not the 345 but a doubt about what has been measured all
along. Every one of those figures is a **symbol-table** difference, and the symbol table is a debug
dump -- the GOTO program is what gets verified. If the local arm's GOTO is identical with these
fixes in place and the suites stay green, then the conversion is safe and nine sections of
symbol-table accounting have been holding it back for a cosmetic reason.

So the next measurement is the local arm's GOTO cost, with all four fixes, against a base from the
same commit. §63's 2 112 does not answer it -- that was both arms converted and none of the fixes.
If the GOTO is clean the arm converts and Phase 6 moves; if not, §71's recommendation stands and
the choice is a `type2t` base-class qualifier field against accepting the rendering difference.

## 73. 106, not 3 003 -- and fifteen of them abort (2026-09-16)

§72 doubted the criterion: every figure from §68 onward was a symbol-table difference, and the
symbol table is a debug dump rather than the program that gets verified. Measured, the doubt was
right and the hope behind it was wrong.

Converting `clang_c_convert.cpp:659` with all four seam fixes in place, both arms from the same
commit: **106 of 8 682** goto programs differ, against 3 003 symbol tables. So 97% of what five
sections measured was rendering. The carries were correct -- the seam invents less now -- but the
number they chased was the wrong one, and the "nine more sections" projection rested on it.

Of the 106, **91 differ benignly and 15 abort**, across three distinct assertions: seven a null
`symbol`, four the `sz % a == 0` padding assertion that §67 traced to IREP2 having no bitfield
type, and four a failed struct member lookup. `regression/esbmc/github_571_3` is one of the
padding four and has `unsigned b : 12` in its source, so that cause is shared with the static arm.
The other two are recorded and not diagnosed.

So neither arm converts, but the obstacle has changed shape: not thousands of differences needing
more carries, but **fifteen programs failing hard for three reasons**, one known and two not. For
the first time in this investigation the remaining work is a list rather than a slope.

`scope-clang-c-irep2.md` §159 has the breakdown. Phase 6 stays at B-2\* 19.

## 74. Seven of the fifteen are a precondition, not a defect (2026-09-16)

§73 left three abort causes on clang-c's local value-write arm, two of them undiagnosed. The
largest is now diagnosed, by instrumenting the failure rather than reasoning about it.

Six of the seven `symbol' aborts are variadic programs, and the missing identifier is
`tag-struct __va_list_tag`. That symbol **is** in the table -- `--symbol-table-only` without the
conversion shows it with its four members -- so the name is right and the timing is wrong: it is
not there yet when `migrate_expr(val)` runs at `clang_c_convert.cpp:659`. `namespacet::follow`
then asserts.

That is the blocker §146 listed third and `scope-python-irep2.md` §6.1 named first: a symbol that
does not exist yet. It is a constraint on *where* a value may be converted, not a defect to repair
-- at converter time the clang AST is the only complete source, and a migration that resolves a
type through the namespace is asking the symbol table a question it cannot answer.

```
7  `symbol' failed        §53's precondition -- tag not in the table yet
4  `sz % a == 0'          no bit_field2t (§67)
4  component lookup       undiagnosed
```

Two causes known, of two different kinds: one wants a type kind built, the other says this site
cannot be converted at all. Neither is a rendering difference and neither yields to another
attribute carry -- which retires the §69-§72 approach on evidence.

## 75. All fifteen accounted for (2026-09-16)

§74 left one abort group undiagnosed on clang-c's local value-write arm. It is diagnosed, and the
list is now complete.

All four are `valarray` tests, and dumping the source type's components at the failure gives the
answer directly:

```
member=c:@N@std@S@slice@F@size#1  source_type_id=3 (struct)
components: _start, _length, _stride
```

The member is a **method**; the resolved struct has only data members. Legacy
`struct_union_typet` keeps methods in a separate `methods()` list (`std_types.h:204-211`, irep key
`"methods"`), and `grep -c methods src/util/irep/migrate.cpp` is **0** -- the seam migrates
components and never methods. It does not normally bite because `member2t`'s assertion is skipped
for an unresolved source type, which is what a method access usually carries; converting the value
write makes the source type resolved, so the check applies and the method is not there.

```
7  the tag symbol is not in the table yet   §53's precondition  → this site cannot convert
4  no bit_field2t                                               → a new type2t kind
4  a resolved struct has no methods                              → see §76: the access is transient
```

Three causes, three kinds of answer, none an attribute carry. That is the point worth keeping: the
arm was never 3 341 differences away from converting -- it was three structural questions away, and
97% of the differences were a debug dump. §69 through §72 removed real losses and none of them was
on this list.

## 76. The third group was a wrong assertion, not a missing carry (2026-09-16)

§75 listed group 3 as "methods() must cross the seam". Reading one more field of the failing node
says otherwise. The member's own type is `code` and the source is a plain object symbol, so the
shape is `OBJECT.f` with `f` a function designator -- and an in-tree arm exists to consume exactly
that: `clang_cpp_adjust_irep2`'s `is_cpp_member_call` is `is_member2t && is_code_type &&
!member.empty()`, and its `adjust_cpp_member` resolves the member through the namespace, aborting if
it is absent and asserting the symbol is code. The legacy counterpart
(`clang_cpp_adjust_expr.cpp:210-248`) does the same for the three frontends that run it -- clang-cpp,
Solidity and Python. So the shape is transient, like the three source shapes the assertion already
tolerates, and for the same reason: a declaration's value is migrated during conversion, before the
adjuster runs.

The assertion also never checked anything here. A code-typed member is always a method -- by C17
6.7.2.1p3 for the clang frontends ("a structure or union shall not contain a member with incomplete
or function type"), and by measurement for the three that build struct types programmatically: none
of the 29 `components().push_back` sites pushes a code type. Methods are not components on either
side -- legacy's own `get_component` searches `components()` only (`std_types.cpp:45-56`) -- so the
lookup could only produce a spurious abort. The power is re-established upstream instead, by the
namespace lookup above, which verifies the method exists *as a symbol*; and the diff asserts the
converse, that a code-typed member must not resolve to a component, keeping a tripwire for the
#4566 shape.

The fix adds one disjunct to an `assert` under `#ifndef NDEBUG`. A disjunct can only make an
assertion pass more often, so nothing else can move, and a release build is unaffected. Measured with
the local-arm conversion applied: all four `valarray` programs go from `SIGABRT` to the verdict their
descriptor asks for. Eleven of the fifteen remain -- 7 under §74's precondition, 4 needing a
`bit_field2t`.

`methods()` still does not cross the seam. That question survives, narrowed to class **type** writes:
three consumers read the list back through `symbolt::get_type()` --
`goto-programs/destructor.cpp:21-23`, `solidity-frontend/solidity_convert_builtin.cpp:266`, and
`clang-cpp-frontend/clang_cpp_convert.cpp:3430`. The last is the base-class method-inheritance loop
and is the worst of the three: it would not abort on an empty list, it would silently give the
derived class no inherited methods. So the carry costs destructor lowering *and* C++ method
inheritance -- not the value write this sequence was chasing.

## 77. Solidity's builtin cluster, and the fourth name loss (2026-09-16)

`solidity_convert_call.cpp` was the densest convertible cluster left anywhere -- 19 of 144 remaining
B-2* writes, one repeated idiom across the synthesised low-level-call builtins. Nine landed: seven
`code_typet` writes and two `gen_zero` writes hoisted into a typed local so a silent fall back to the
legacy overload cannot compile. Every converted line is exercised -- the six unconditional builtins in
523 of 525 tests each, the thinnest site in one (`delegate_shadow_8`) -- proven by sweeping for the
symbol each builtin synthesises.

The oracle is worth stating precisely, because the obvious one is vacuous. Over all 525 tests both
`-only` dumps are byte-identical, but that is blind to exactly the field at risk: clearing the
argument identifiers before the store leaves the suite green *and* the dumps identical, because
`from_type` prints argument types only. What pins the seven type writes is
`migrate_symbol_type`'s round-trip assertion (`migrate.cpp:477`), read on every symbol type via
`goto_convert_functions.cpp:1819` -- delete the `argument_names` carry and the build itself stops. The
two value writes are verification-inert (the GOTO reads the `code_declt` operand on the next line), so
nothing end-to-end can pin them; a unit test does, asserting the two `gen_zero` overloads agree on
every type reachable there, since they demonstrably disagree elsewhere.

The remaining ten are GOTO-neutral too but move 523 of 525 symbol-table dumps, and the cause is
generic rather than Solidity's: `symbol_expr` sets both `identifier` and `name`
(`util/expr/expr_util.cpp:239-245`), `symbol2t` carries only `thename`, so a back-migrated symbol
expression is a second, inequivalent spelling of the same symbol. `get_shorthands` compares whole
`exprt`s in a `std::set`, so the two spellings register a namespace collision and the printer emits
full mangled ids. That is the fourth name the seam has dropped, after `argument_base_names` (§44),
`member_base_names` (§46) and `#cformat` (§69).

It is also the one with a semantic precedent rather than a cosmetic one.
`clang_c_adjust::do_special_functions` (`clang_c_adjust_expr.cpp:1406`) dispatches every builtin
lowering on `to_symbol_expr(f_op).name()`, so a callee missing it stops matching -- §90.2 records the
result, an `assert` left as a plain `FUNCTION_CALL` -- and `clang_c_adjust_irep2` already patches
around it twice by hand (`:1597`, `:1647`) with
`name(get_pretty_name(id2string(id)))`.

So the fix is a *derivation*, not a new field: `get_pretty_name` (`util/symtab/pretty.h:9`) is a pure
string function, needing no symbol table and no growth in `symbol2t`, which is the most-constructed
node in the tool. Doing it once in `migrate_expr_back` would retire both workarounds, the §90.2 class,
and these ten writes together. It still needs its own corpus-wide A/B, because setting `name` changes
`irept::operator==` for every back-migrated symbol expression -- which is simultaneously the point and
the risk.

Solidity B-2* 65 -> 56; repo total 144 -> 135.

## 78. The fourth name loss was a printer bug (2026-09-16)

§77 deferred ten Solidity writes because `migrate_expr_back` drops the `name` `symbol_expr` sets, so
one symbol reaches the printer in two spellings and `get_shorthands` reports a namespace collision.
The premise was right and the conclusion was wrong: the defect is in the question `get_shorthands`
asks, not in the seam.

It compared whole `exprt`s to decide whether a shorthand was ambiguous, and that test was a tautology:
`symbols` is a `std::set<exprt>` ordered by `compare()`, and `compare()` and `operator==` ignore the
same field (comments, `irep.cpp:186-205`), so every pair of distinct elements is unequal and the guard
marked every clash. Comparing identifiers is the first form that distinguishes anything, and it is
sound because the identifier already carries the SSA renaming (`symbol2t::get_symbol_name` appends
`?l1!thr` and `&node#l2`, `irep2_expr.cpp:198-225`), while `next_symbol` and `nondet_symbol` -- the two
kinds that could share an identifier meaning different values -- are never collected
(`c_expr2string.cpp:31-38`).

It is a live defect independent of the migration: of 5864 clashes over the Solidity corpus, 12 are two
spellings of one symbol, in twelve named tests. Three consumers inherit the function, and the one that
matters most is `goto2c::expr2ct`, which emits C that must compile: a declaration took the short name
while a use took the mangled one, naming an identifier the output never declared. Two invariants made
this worth care rather than a one-liner -- `goto_coverage.cpp:818-828` warns that altering `from_expr`
formatting can silently deflate k-path coverage, and `witnesses.cpp:939-959` builds SV-COMP witness
assignments through it. `goto-transcoder` 268/268, `goto-coverage` 144/144 (67 of its descriptors pin a
percentage), `witnesses` 163/163; the change carries `needs-svcomp-run`.

The lesson generalises past this instance. Three of the four name losses so far were fixed by carrying
the field (§44, §46, §69). This one should not be, and nor should it be fixed by deriving the name in
`migrate_expr_back`: a consumer that treats two spellings of one symbol as two symbols is wrong
whether or not the seam preserves spelling. Before adding a field to carry a marker across, it is
worth asking whether the reader's use of it is defensible -- here it was not, and the fix is a line in
the reader rather than storage in the hottest node in the tool.

## 79. Zero in solidity_convert_call.cpp, and what the detour cost (2026-09-16)

The ten writes §78 deferred are in, and inert: base against change over all 526 Solidity tests,
`--goto-functions-only` and `--symbol-table-only` both byte-identical, 0 of 526 on either, against 523
of 525 symbol tables before the printer was fixed. The file is at zero B-2* residue, 19 of 19.
Solidity 56 -> 46; the repo total 135 -> 125.

The eight body writes are gated differently from the type writes of §77. `migrate_symbol_value`'s
round-trip assertion skips function bodies by design (`migrate.cpp:496`), so what pins them is the
byte-identical GOTO -- which for a function body is the stronger instrument, not a weaker one, because
goto-convert builds the GOTO *from* the value written. The two local-symbol writes are covered by that
assertion on an asserts build.

Worth keeping from the detour: §78 priced these ten at reconstructing `name` in `migrate_expr_back`,
i.e. adding a derivation to the most-constructed node's back-migration to satisfy a consumer that was
wrong. The consumer's test turned out to be a tautology, and fixing it cost one line and repaired a
live defect in all three printers. The general form: when a marker appears not to survive the seam,
price fixing the reader before paying to carry the marker.

## 80. `#cpp_type` crosses the seam (2026-09-17)

The fifth attribute to be carried, after `argument_base_names` (§44), `member_base_names` (§46),
`cformat` (§69) and a symbol's `name` -- which was *not* carried, because §78 found its reader was
wrong. This one's reader is right, so it is carried.

`irep_idt cpp_type`, unreflected, on `unsignedbv_type2t`, `signedbv_type2t` and `floatbv_type2t`, both
directions in `migrate_type`, back-write guarded on non-empty. The kinds come from enumerating the
attribute's **writers**, not from sampling a corpus -- `scope-python-irep2.md` §9.3 records what
sampling cost. Only the signedbv arm is carried because a *Python* consumer reads it; unsignedbv is
platform symmetry under `char_is_unsigned` plus `goto2c`, and floatbv has no Python reader at all and is
carried for `cpp_expr2string` and the exception-id path (§10.1).

It also costs something worth stating: `sizeof` goes 48 -> 56 on the two bitvector kinds -- the most
constructed nodes in the tool -- and leaves `fields_cover_class` with zero margin, so each kind now pins
its own layout with a `static_assert`. A carry is not free even when it is unreflected.

Why it had to be carried: `python_converter::get_python_type_category` (`converter_binop.cpp:619`)
distinguishes a 1-char string element from an 8-bit int by the spelling, so dropping it turns
`val = "hello"[0]; assert val == "h"` into a false alarm. That defect was *predicted* in
`scope-python-irep2.md` §3, re-derived wrongly in §9's first attempt, and is now pinned by
`regression/python/github_4715_cpp_type_char{,_fail}` plus a unit test that asserts the spelling is no
part of the type's identity.

It unblocks eight of the eleven writes in `handle_assignment_type_adjustments`; the other three
lose markers the carry does not cover (`scope-python-irep2.md` §10.4). By §3's table it also unblocks
the ten in `converter_funcdef.cpp` -- which is the next cluster.

The pattern across the five is now clear enough to state as a rule. When a marker does not survive the
seam, there are three answers and the choice is empirical: carry it as an unreflected field (four of
five), fix the reader if the reader is wrong (§78), or change the type model if the marker is really a
distinct type (`scope-python-irep2.md` §8.1, still open). What settles it is who reads the marker and
whether their use of it is defensible -- not how easy the carry is.

## 81. Twenty-one of Python's B-2* were not symbol-table writes (2026-09-24)

`bars.py --list` against master `dae0885ed3` printed 52 Python sites, and 21 of them are
`constant_exprt::set_value` -- the setter for a literal's bit string, as in
`type_id.set_value(integer2binary(hash, width))` or `none_expr.set_value("NULL")`. B-2 is defined
over symbol-table writes; these build an expression, which B-1 already counts. They shared the
spelling `.set_value(` and nothing else.

`bars.py` now skips a write whose receiver is declared `constant_exprt` in the same file, and the raw
column still reports the §1 grep unchanged. Python B-2* 52 -> 31, repo total 122 -> 101; no other
frontend moves. `test_bars.py` pins both directions: the constant's bit string does not count, a
symbol's `set_value(c)` with a constant *argument* still does.

What the 31 are, by §11 of `scope-python-irep2.md` and this file's §57: the funcdef type writes
(six of which PR #7888 converts), the program-entry and function bodies that must stay legacy, and
the assignment writes blocked on markers the seam does not carry.

A second over-count of the same kind: `gen_zero`, `gen_one` and `gen_nondet` have a legacy and an IREP2
overload, so the script counted every call. It now resolves them by their first argument, as it already
does for a bare name. That removes `jimple-language.cpp:109` (`gen_zero(t, true)` over a
`const type2tc &t`), which `scope-jimple-irep2.md` §35.2 had already found IREP2 by inspection, so the
script now agrees jimple meets B-2: jimple B-2* 1 -> 0, total 101 -> 100.

## 82. `#python_aggregate` crosses the seam (2026-09-25)

The sixth carried attribute, after §80's `#cpp_type`. `irep_idt python_aggregate` on `struct_type2t`,
unreflected like `alignment`, both directions in `migrate_type`, back-write guarded on non-empty.

Why carry rather than derive: the kind ("tuple", "dict", "optional") looks derivable from the tag
(`tag-tuple_*`, `__python_dict__`, `tag-Optional_*`), but a user class's tag is `tag-<name>`, so a class
named `tuple_x` would read as a tuple. #5424 introduced the marker for exactly that distinction. The
reader, `python_aggregate_kind`, is right; so by §80's rule the marker is carried.

It lands the tuple arm `scope-python-irep2.md` §10.4 had to keep legacy
(`handle_assignment_type_adjustments`). The seven tests §10.4 lists -- `tuple9{,_fail}`,
`tuple17-nondet`, `tuple_str_membership`, `github_5936_type_is`, `humaneval_146`, `humaneval_78` --
pass with the arm converted and all fail with only the back-write mutated out; `unit/util/migrate.test.cpp`
fails the same way and pins that an unmarked struct gains no key and that the kind is no part of the
type's identity.

It also changes output: over the Python suites 25 symbol tables now keep a `#python_aggregate` that an
earlier IREP2-side write had silently dropped. All 25 tests pass; none changed verdict. Python B-2*
52 -> 51 against `dae0885ed3`.

## 83. The sixth loss, fixed in the reader (2026-09-17)

`code_typet::argumentt` carries both `identifier` and `#identifier`. §44's carry moved the `#` one, and
`argumentt::get_identifier()` reads that, so the carry looked complete -- but the plain key, which lives
in `named_sub`, was never touched. `scope-python-irep2.md` §11.3.1 has the measured diff.

The consequence was a wrong verdict, not a crash: `copy_instance_attributes`
(`converter_funcall.cpp:1537`) keyed on the plain identifier, so a function type stored IREP2-side made
it propagate nothing and Python's pass-by-object-reference modelling silently stopped working.

The fix is the reader. Both keys are written from one string at the parameter's only writer, so
`get_identifier()` is exactly equivalent and survives -- two accessor changes, no field, no size cost.
That is §80's second route taken for the first time, and the contrast with §10 is the useful part: the
same problem shape cost eight bytes on the three most-constructed type kinds when answered with a carry
and two call sites when answered in the reader. Which route is right is not a matter of taste; it is
whether the reader had a reason to want the marker it lost. `copy_instance_attributes` did not.

Two of the six losses so far were a plain key mistaken for its `#` twin, so when a node carries both,
check which key each accessor reads before believing a carry covers it.

The probe lesson wants stating carefully, because the obvious version of it is wrong here. `full_eq` over
`==` is right in general -- `==` compares `named_sub` but not comments (`irep.cpp:186-205`) -- but the
plain `identifier` lives in `named_sub`, so `==` *would* have found this one. What `==` cannot see are the
argument's `#location` and `#default_value`, and the second of those was missed for a different reason
entirely: the probe ran on a function with no default argument. **The blind spot was the probe's input,
not its comparator** (`scope-python-irep2.md` §11.3.3). Choosing the comparator carefully is cheap;
choosing an input that can exhibit every key the node can carry is the part that needs thought.

## 84. §31.1's three sites abort instead of falling back (2026-11-23)

Phase 1 is the earliest open phase, and §31.4 put three of its five origin sites first: a native
`break` or `continue` with no target, and a `code_decl2t` whose symbol is absent from the context.
The arms now `log_error` and `abort()` where they returned false. The legacy converter the fallback
reaches aborts at the same points (`convert_break`, `convert_continue`; `convert_decl` asserts, and
under `NDEBUG` dereferences the null symbol), so a run that reaches one of them still ends without a
verdict. `return false` lines in `convert_native_rec`: 12 -> 9 (§30.4 counted 11, and one more has been added since); origin sites 5 -> 2.

Two things make "the fallback would also abort" hold. The native while, do-while, for and switch arms
call `set_break`/`set_continue` at the same four constructs as `convert_while`, `convert_dowhile`,
`convert_for` and `convert_switch`. `convert_native_rec` is only called from itself and
`try_convert_body_native`, so a body the legacy converter handles never re-enters it with
different targets.

Measured: `--goto-functions-only` with each test's flags over 17 881 tests (`esbmc`, `esbmc-cpp`,
`cbmc`, `esbmc-solidity`, `jimple`, `python`). No run prints either new diagnostic. The 921 runs that
exit non-zero print the same output under the unpatched binary, apart from timings, clang AST pointer
addresses and temp paths. Because nothing reaches the three sites, the other 16 960 take the same path
as before. This is the first decline census to include Solidity, which §29.4 and §30.4 left
unmeasured: 545 tests, none reaching these sites. That covers these three sites only, not
the full per-site census the status block asks for.

No regression test can tell the two binaries apart. An input that reaches one of the sites aborts
under both. Clang rejects a stray `break` before conversion. Python does not, because `ast.parse`
accepts one at module level, so `x = 1` followed by `break` reaches the native arm, and both binaries
print `break without target` and abort. There are no new tests, and the census is the measurement.

Next in Phase 1 is §31.2, the nil `for` condition. Jimple's and Solidity's loop lowering still has to be
read for a `code_for2t` producer. If neither produces one, the guard becomes an abort the same way.
§31.3's expression-statement code operand, and a Solidity decline census over all five sites, come after it.

## 85. §31.2's nil `for` condition had a producer, and now aborts (2026-11-28)

§31.2 left Jimple and Solidity unread. Jimple builds no `for` at all. Solidity does produce a nil
condition. `get_statement` defaults the condition to `true` only when the `condition` key is
absent. When the key holds JSON `null`, it calls `get_expr`, which maps `null` to `NullExpr` and
then to `nil_exprt`. solc 0.8.28 leaves the key out for an omitted condition. A hand-edited AST
with `"condition": null` shows the cost. The native arm declines, `convert_for` migrates the nil
operand into `IF !nil THEN GOTO`, and every verifying run then segfaults, first in
`goto_array_loop_summary`. With `--no-summarize-array-loops` it segfaults later. So the fallback
never produced a verdict here.

Two changes. The Solidity `for` lowering treats a null `condition` the same as an absent one, so
the condition becomes `true` (`regression/esbmc-solidity/for_null_cond_{1,2}`). With no producer
left, the native arm now aborts with `for without condition`, the same way §84 handled its three
sites. Origin sites: 2 -> 1. Reverting the frontend fix makes both tests stop at that diagnostic
instead of a SIGSEGV, so the abort is live under a mutant. Mapping null to `false` instead flips
`for_null_cond_1`.

This is not covered: a null `initializationExpression` or `loopExpression` is still refused at
`operator[]` with a JSON type error (exit 6). That is a refusal, not a verdict, and is left as it
was.

Next in Phase 1 is §31.3's expression-statement code operand, the last origin site. After that
comes the Solidity decline census over the round-trip fallback.

## 86. §31.3's expression-statement code operand is delegated, not declined (2026-11-28)

`convert_expression` sends a code-typed operand of any statement kind to `convert()`. The native
`code_expression2t` arm did that only for `cpp-throw` and returned false for every other code
statement. That `return false` sent the whole function to `goto_convert_rec` on the round-tripped
body, where the same `convert_expression` reached the same `convert()`. The arm now delegates every
code operand. This is the legacy behaviour, so no verdict can depend on it, and it needs neither an
abort nor a producer survey. Origin sites: 1 -> 0. `return false` lines in `convert_native_rec`:
8 -> 7.

The two paths agree on the operand's locations. On the fallback, `restore_value_locations(body,
locationt())` recurses into the code operand with the statement's own location, or the inherited one
when the statement has none. The arm passes `effective_location(stmt.location, inherited)`, which is
the same test. Both calls go through `convert_native_full_expression` and `convert_full_expression`,
so the full-expression temporaries are destroyed the same way. The native loop and switch arms set
the break and continue targets where the legacy ones do (§84).

Measured: a temporary marker on the arm, `--goto-functions-only` with each test's flags, on 6 993
tests: all of `esbmc-cpp` (3 386), `esbmc-solidity` (547) and `jimple` (37), and the first 3 023 of
`python`'s 9 929 in directory order. None timed out. Every hit was `cpp-throw` (3 071 tests: 1 611 C++,
1 460 Python), so none of these runs reaches the guard that was
deleted, and none changes path. No censused test produces another code operand, so a regression test
cannot tell the two binaries apart. `unit/goto-programs/native_expression_code_operand`
hand-builds two bodies: an assignment as the operand, and a block as the operand. It requires
`try_convert_body_native` to accept each one and to emit the same instructions as `goto_convert_rec`.
Restoring the guard fails both cases, and dropping the `convert()` call fails the test.

Not covered: the unit test's legacy side skips `restore_value_locations`, which is file-static. For an
operand whose instructions carry value locations (a ternary), it cannot detect a location mismatch.
The census did not cover `esbmc`, `cbmc`, the `esbmc-cpp11`..`esbmc-cpp23` suites or the rest of
`python`.

Phase 1's origin sites from §31 are all settled. The fallback itself is still there: the
`do`/`while` and `switch` body guards (an empty body, an unbalanced destructor stack), the
unsupported-kind default, and `--no-irep2-native-body`. Next comes the Solidity decline census over
those, then the C-Dead case for deleting `goto_convert_rec`'s whole-body call.

## 87. The remaining fallback guards, censused over Solidity and the C/C++ suites (2026-11-28)

§86 left the `do`/`while` and `switch` body guards, the unsupported-kind default and
`--no-irep2-native-body` as the fallback's remaining decline sites. A temporary `fprintf` marker
on each of them, plus the three per-statement delegations (`if`, `while`, `for`) and the whole-body
fallback in `convert_function`, counted how many tests reach each under `--goto-functions-only`
with the test's own flags. The markers were not committed.

| suite | tests | do-while guard | switch guard | unsupported-kind default | whole-body fallback |
|---|---:|---:|---:|---:|---:|
| `esbmc-solidity` (`.solast` input, no `solc` needed) | 547 | 0 | 0 | 0 | 0 |
| `esbmc` | 3 868 | 0 | 0 | 0 | 3 |
| `cbmc` | 268 | 0 | 0 | 0 | 0 |
| `esbmc-cpp11`, `-cpp14`, `-cpp17`, `-cpp20`, `-cpp23`, `cstd` | 173 | 0 | 0 | 0 | 0 |

The three whole-body fallbacks are `github_10168_legacy`, `github_10769_while_pure_first_legacy_fail`
and `github_4715_irep2_native_body_optout_01`. All three pass `--no-irep2-native-body`, so they
take the fallback by request, not by decline. The Solidity suite never reaches any guard, which is
the census §84 and §86 asked for. Solidity does reach the delegation arms: 532 of 547 tests run
the `if` and `while` delegations in every run (the same 4 and 3 in each, so a shared builtin
function), and 34 `esbmc` runs reach the `for` delegation. A delegation hands one statement to the
legacy `convert` and then continues natively, so it is not a decline and does not reach the
whole-body fallback.

Not covered: `jimple` (the build here has no JDK), the 9 929 `python` tests (a run capped at 560 s
did not finish and its count is not usable, so §86's first 3 023 stand as the only Python
measurement), and the other `esbmc-*` and `cuda`/`cheri` suites. A zero here says no corpus test reaches a
guard. It does not show that no input can, so converting a guard to an abort would still need the
legacy-equivalence argument §84 made for break and continue.

No source change accompanies this section and no test can pin a zero, so there is no mutation
check. Next in Phase 1 is the C-Dead case: either argue each of the three guards unreachable or
make each abort as in §84, then delete `goto_convert_rec`'s whole-body call.

## 88. The whole-body fallback over jimple, Python and the C++ tree (2026-11-28)

§87 left `jimple`, the 9 929 `python` tests and the `esbmc-cpp` tree uncovered. A separate run
covers them, for the whole-body fallback only: a temporary `fprintf` in `convert_function`, on the
branch that discards `try_convert_body_native` and calls `goto_convert_rec`, printing the function
id. Each test ran as `esbmc <file> <test.desc flags> --goto-functions-only` on a RelWithDebInfo
build with Z3 and the Solidity frontend. The print was not committed.

| suite | tests | whole-body fallback |
|---|---:|---:|
| `jimple` | 37 | 0 |
| `python` | 9 929 | 0 |
| `esbmc-cpp` (recursive) | 3 389 | 3 |

The three hits pass `--no-irep2-native-body` (`*_legacy`, `*_optout_*`) and report
`__ESBMC_ltl_sample`, so they take the fallback by request, like §87's three in `esbmc`. No test
that attempts the native path declined.

The run measured `d9a6c87f6`, before #11162, when §31.3's expression-statement code operand was
still a decline site. #11162 removed that site without adding one, so it cannot turn these zeros
into hits. Other changes since `d9a6c87f6` were not re-measured.

Producers of the kinds the final `return false` of `convert_native_rec` declines: `code_asm2t` has
no producer in a frontend body (the clang C frontend turns `GCCAsmStmt` and `MSAsmStmt` into
`code_skipt`, `clang_c_convert.cpp`, and no other file builds a statement `"asm"`). A `printf` code
statement is built only inside `goto_convert`'s `builtin_functions.cpp`, after the body is
converted. This was read from the code, not probed, and it covers these two kinds only.

Not covered: the marker sat on the whole-body fallback, not on each guard, so these suites have no
per-guard counts. Statement kinds that `convert()` sends to `OTHER` or other handlers and that
`convert_native_rec` has no arm for are not settled, and `--goto-functions-only` exercises only
conversion. A zero here is evidence, per §30.2, not a proof.

## 89. The unsupported-kind default delegates dead, printf, free and asm (2026-11-28)

§88 left the final `return false` of `convert_native_rec`, the unsupported-kind default, as the
last guard besides the `do`/`while` and `switch` body guards. The code kinds with no native arm
are `code_dead2t`, `code_printf2t`, `code_free2t`, `code_asm2t`, `code_cpp_delete2t`,
`code_cpp_del_array2t`. For four of them `convert()` does nothing structural: it
copies the statement as `DEAD` (dead) or `OTHER` (the rest). Those four now take the same
delegation as the `cpp-throw` arm: `migrate_expr_back`, `restore_value_locations` with the
statement's effective location, `convert(to_code(op), dest)`. That is what the whole-body
fallback does to them, so a body that held one used to be converted by `goto_convert_rec` on the
round-tripped body and is now converted natively with the same calls. `statement_location` gained
the four kinds, so a `case` label on one reports its location.

`code_cpp_delete2t` and `code_cpp_del_array2t` stay declined. They back-migrate to an `exprt`
whose id is `cpp_delete` rather than `code` (`migrate.cpp`, `migrate_expr_back_rest4`), so
`convert()` cannot take them and migrating the result forward throws `migrate expr failed`. The
fallback has the same problem. A unit test that delegated them failed on that exception, which is
how this was found. C++ `delete` reaches goto-convert as a `sideeffect2t`, not as a statement.

No frontend builds the four delegated kinds in a function body: the clang C frontend turns
`GCCAsmStmt`/`MSAsmStmt` into `code_skipt`, and `printf`, `free` and `dead` statements are built
inside `goto_convert` after the body is converted (§88). Read from the code, not probed. So no
regression test reaches the arm and §87/§88's zero counts stand. `unit/goto-programs/
native_delegated_code` hand-builds one body per kind, between two assignments, and requires
`try_convert_body_native` to accept it and to emit the same instructions, guards, codes and
locations as `goto_convert_rec` on the round-tripped body. Disabling the arm fails all four cases.

Not covered: the unit test's legacy side skips `restore_value_locations` (file-static), so an
operand carrying a value location (a ternary in a `free` or `printf` argument) is not compared.
The `do`/`while` and `switch` body guards and `--no-irep2-native-body` are unchanged, and the
fallback is still there. Next in Phase 1: argue those two guards unreachable or make them abort,
then delete the whole-body call.

## 90. The switch body guard delegates (2026-11-28)

§87 left the `switch` body guard as a decline site. It now takes the do-while arm's route (#11193):
when the body fails natively or leaves a scope-exit entry on the destructor stack, the arm rolls
back the temp counter, context mark and targets, and converts that one statement with
`convert_switch`. The location instruction the arm used to add before converting the body is now
added just before the pieces are appended, so a delegated switch does not get it twice.

The reachable case is a non-static local declared directly as the switch body, outside a block
(the decl arm pushes a `code_dead` nothing unwinds). `unit/goto-programs/
native_expression_code_operand` pins it and fails on the previous source. A body that fails
natively is not reachable today: the only kind with no arm is `code_cpp_delete2t`, which the
fallback cannot convert either (§89). `--goto-functions-only` output for an ordinary switch is
identical with and without `--no-irep2-native-body`.

Not run: SV-COMP, the full `-L esbmc` suite (the 38 switch-named tests and 148 native-body tests
pass), other solvers. Remaining in Phase 1: the `code_cpp_delete` default and
`--no-irep2-native-body`; then delete the whole-body call.

## 91. A cpp delete statement is delegated, and its back-migration is a `code` node (2026-11-29)

§89 left `code_cpp_delete2t` and `code_cpp_del_array2t` declined because they back-migrated to an
`exprt` whose id was `cpp_delete`, not `code`. The forward arm in `migrate_expr` expects `code`
with `statement` `cpp_delete` or `cpp_delete[]`, so the round trip was not closed. The back
arms now build `code` nodes with that statement (`cpp_expr2string` reads both spellings).

With that, `convert()` takes the statement and `convert_cpp_delete` re-emits the same `OTHER`
instruction: the operand is already converted and carries no `destructor`. The two kinds join
`is_delegated_code` and `statement_location`, so no code kind is left to reach the final
`return false` of `convert_native_rec`; only a non-code expression there still declines. A
frontend never builds either kind in a function body (C++ `delete` is a `sideeffect2t`, §89), so
no regression test reaches the arm and §87/§88's zero counts stand.

`unit/goto-programs/native_delegated_code` gained one case per kind, comparing the native and
legacy output, and a migrate round-trip case. Reverting the back-migration fails all three;
reverting the dispatcher change fails the two conversion cases. Remaining in Phase 1: argue the
`for`-init and `switch` guards unreachable (the `switch` body now delegates, #11209), then
delete the whole-body call.

## 92. What still declines, and what the legacy converter does with it (2026-11-29)

§91 left the `for`-init and `switch` guards to be argued unreachable. Reading `convert_native_rec`
and probing it with a hand-built body shows they are not independent decline sites. A child
returning false is the only way those guards fire, and since §91 the only origin of a false is the
final `return false`: a statement slot that holds a non-code expression.

Positions probed with a non-code `symbol2t` in the slot (`unit/goto-programs/
native_decline_guards`):

| position | native result | what follows |
|---|---|---|
| block operand | declines, dest untouched, destructor stack restored | the fallback's `convert_block` logs `non-code operand in this block` and aborts |
| `for` init | declines, same | fallback re-converts the whole body |
| label body | declines, same | fallback re-converts the whole body |
| `for`/`while`/`do-while`/`switch` body | delegates to `convert_for` etc. | `convert_controlled` wraps it in a block and aborts as above |
| `switch` case body, `if` branch | not a decline: the enclosing arm delegates, or `convert_ifthenelse` aborts | a switch-case slot is accepted by the legacy converter without a diagnostic |

The last row is a finding, not a fix. A non-code expression as a `switch` case body is converted by
the legacy path without complaint, so it is a candidate for an abort rather than a silent copy. It
is not changed here: no frontend produces it, and a verdict change is out of scope for a test and
documentation step.

The new unit cases pin the first three rows. Each also converts the same shape with a code operand
and requires the native path to take it. Replacing the final `return false` with `return true`
fails all three; dropping the `for`-init guard fails the `for` case; dropping the label guard fails
the label case.

No source changed. Deleting the whole-body call still needs the three decline origins above made
aborts (the block case already aborts in the fallback, so it is the closest), and
`--no-irep2-native-body` removed with it. Not run: SV-COMP, other solvers, the full `-L esbmc`
suite (113 switch/label/goto/for/native regressions and the 901 non-regression ctest cases pass).

## 93. A non-code statement slot aborts in the native body (2026-11-29)

§92 found that the final `return false` of `convert_native_rec` is reached only for a non-code
expression in a statement slot, and that the legacy converter gives such a slot no meaning: the
block case aborts, and the label and `for`-init cases pass the expression to `to_code`. The arm now
logs the expression and aborts, as `convert_block` does, so the three decline origins of §92 no
longer reach the whole-body fallback. Behaviour for a code operand is unchanged. A frontend
never builds a non-code statement, so no regression test reaches the arm.

`unit/goto-programs/native_decline_guards` now checks that the native path takes each of the three
shapes with a code operand and that a forked child aborts with SIGABRT for a non-code one.
Restoring `return false` fails all three abort cases.

Remaining in Phase 1: `--no-irep2-native-body` and the whole-body call it keeps alive. Not run:
SV-COMP, other solvers.

## 94. The whole-body fallback is removed (2026-11-29)

§93 left `--no-irep2-native-body` and the whole-body `goto_convert_rec` call as Phase 1's last
residue. `convert_function` now requires `try_convert_body_native` to succeed and aborts with the
function id otherwise; the temp-counter, context and target rollback that only served the
fallback is gone. `--no-irep2-native-body` is accepted and does nothing, like `--no-irep2-bodies`
before it.

The 17 regression tests that passed the flag (`*_legacy`, `*_optout_*`, `*_floordiv_loc_02/04/06`,
`*_ternary_loc_02`, `github_6759_02`, the jimple `legacy_body_throw` pair) all still pass with the
flag inert, so on those inputs the native and legacy outputs agree. They are now native-path
tests under legacy names; they are not renamed here. The change adds no test: no input a
frontend builds reaches the decline (§87, §88, §93), so the abort is unreachable and there is
nothing to mutate.

Run: the 17 flag tests, 444 switch/label/goto/loop/temporary/4715 regressions across `esbmc`,
`esbmc-cpp/cpp`, `esbmc-solidity` and `jimple`, and 928 unit tests, all passing. Not run: the full
`-L esbmc` suite (over the 10 minute cap), SV-COMP, other solvers.


## 95. A function compared with a string aborts in Z3 under the Python flag (2026-12-01)

A stride sample of 830 CORE Python tests, run with and without `--python-irep2-adjust-only`,
disagreed on one test: `github_8473` (`f is not s`, a function against a string). Under the flag
Z3 stopped with "Sorts struct_type_pointer_struct and (Array (_ BitVec 2) (_ BitVec 8)) are
incompatible". Legacy emits `&f == &s[0]`; the flag left `f == s`, because the equality arm of
`python_adjust` only reconciled a Boolean with a number and nothing decayed the operands.

The arm now takes the address of a code-typed operand and decays an array operand to `&a[0]` when
either side has code type, which reproduces legacy's GOTO for this program. Other equalities are
untouched. `irep2_func_str_compare{,_fail}` pin both verdicts; without the arm both fail.

Run: the two new tests, `github_8473`, 82 of 84 `irep2*`/`python_irep2*` tests, and 1008 unit tests.
The two failures (`irep2_only_class_attr_append{,_fail}`) need Bitwuzla, which this build lacks.
Not run: SV-COMP, other solvers, the full Python suite.

## 96. A second Python A/B stride sample: no verdict divergence (2026-12-02)

§95's sample took 830 CORE Python tests. This one takes a disjoint 784 (every twelfth CORE test
from the seventh, in directory order), runs each with and without `--python-irep2-adjust-only`
under Z3 with the options of its `test.desc` and a 40 s limit, and compares the verdict line.

No test changed verdict. Three tests differ otherwise:

- `github_10365` (93 vs 96 properties) and `github_8373_dict_str_function_call_fail` (72 vs 71).
  `--show-claims` lists the same 36 and 32 claims under both settings, except that legacy wraps a
  `char` operand of an equality with a constant in `(signed int)` and the flag does not. The
  property counts differ after symex, not in the claims the frontend emits.
- `github_8966` gives `VERIFICATION SUCCESSFUL` under both, in 10 s on legacy and 37 s under the
  flag. It hit the 40 s limit once under four parallel jobs, which is how it was noticed. It is a
  slowdown to add to the `github_10501_fail` entry in Phase 3, not a verdict difference.

The six `irep2*` tests in the sample pass the flag in their own `test.desc`, so the harness passed
it twice and ESBMC rejected the command line; they are not divergences and are excluded.

Phase 3 still stands on the SV-COMP run and the two-solver gate. Not run: other solvers, SV-COMP.

## 97. A third Python A/B stride sample: no divergence (2026-12-02)

§95 and §96 each found a difference. This sample takes every twenty-fourth CORE test under
`regression/python` from the eleventh, in directory order: 392 tests. Each runs with the options of
its `test.desc` and a 40 s limit, with and without `--python-irep2-adjust-only`, under Z3; the
first `VERIFICATION` or `ERROR` line is compared. Tests whose own flags name `irep2` are skipped.

No test differs in verdict, error or abort. The sample overlaps §96's by construction only where
the two strides coincide. It does not measure property counts, claim lists or run time, so §96's
two non-verdict findings are not extended or closed by it.

Phase 3 still stands on the SV-COMP run and the two-solver gate. Not run: other solvers, SV-COMP,
the rest of the Python suite.

## 98. The coverage side-effect pass takes the guard as an expr2tc (2026-12-03)

`goto_coverage_rm::remove_sideeffect` migrated each instrumented assertion's guard to a legacy
`exprt`, called `remove_sideeffects`, and migrated it back. It now passes the guard to the
`expr2tc` overload, which makes the same round trip only for a guard that has a side effect or is
a ternary.

`--goto-functions-only` output is identical before and after over the 197 regression inputs whose
`test.desc` names a coverage or dead-code option. Only C++ inputs reach a side-effecting guard,
for example `assert(c.next() == 3)`. `goto-coverage/cov_rm_sideeffect_guard` pins it: without the
call, ESBMC dies with SIGSEGV on that input.

Run: `-L goto-coverage` (148 of 150 pass; the two `negating_property_line_*` failures are an
option this build does not register) and 1009 unit tests. Not run: SV-COMP, other solvers.

## 99. Three goto-programs symbol writes take IREP2 directly (2026-12-03)

`add_race_assertions` (the `__ESBMC_races_flag` value), `lower_longjmp` (the `$setjmp_token$` slot
type) and `lift_call_expressions` (the declared callee type) each migrated an IREP2 value back to
a legacy node only to hand it to `symbolt::set_value` / `set_type`. They now call the `expr2tc` /
`type2tc` overloads, so the symbol stores the IREP2 form natively.

`--goto-functions-only` output, timing lines aside, is identical before and after on
`github_9906_dead_frame`, `github_9906_thread` and `github_10991_race_fail`, with and without
`--data-races-check`. The change is behaviour-preserving, so no new test fails when it is reverted;
the existing tests that reach these passes pin it. Not run: SV-COMP, other solvers.

## 100. Transition-system symbol types take IREP2 directly (2026-12-03)

`ts_extraction` (thread-local marker symbols) and `ts_flatten` (the `ts_location` local) migrated a
`type2tc` back to a legacy type only to hand it to `symbolt::set_type`. They now call the `type2tc`
overload and drop the unused `migrate.h` include.

`--goto-functions-only` and `--symbol-table-only` output on `ts_pdr_branches` and
`ts_pdr_branches_fail` is identical to master, though neither dump reaches these symbols (the
flatten pass runs later). The change is behaviour-preserving, so no new test fails when it is
reverted; the `ts_pdr` and `ts_bmc` regression tests reach both sites. Not run: SV-COMP, other
solvers.

## 101. The lifted-call temporary takes an IREP2 type directly (2026-12-03)

`lift_call_expressions` migrated the call's `type2tc` result type back to a legacy type only to
pass it to `symbol_generator::new_symbol`. It now calls the `type2tc` overload, which stores the
type through `symbolt::set_type(type2tc)`, and drops the unused `migrate.h` include. This was the
last `new_symbol` caller outside the frontends that converted an IREP2 type back first.

The change is behaviour-preserving, so no new test fails when it is reverted; the
`goto-transcoder` suite (464 tests, many of which print a `lifted` temporary under
`--goto-functions-only`), `goto-binary` and `cbmc` (270 tests) reach the site and pass. Not run:
SV-COMP, other solvers.

## 102. Three clang-c entry-point symbol types are built as IREP2 (2026-12-03)

`clang_c_maint` built the `__ESBMC_main` and `__ESBMC_static_destructors` function types and the
`argv` string-length slot type as legacy `code_typet` / `uint_type()` only to migrate them forward
into `symbolt::set_type`. It now builds the IREP2 form directly (`code_type2tc` with no arguments
and an empty return, and `uint_type2()`), which is what `migrate_type` produced from those inputs.
The `argv` string slot type and both symbol values are still legacy.

`--symbol-table-only` and `--goto-functions-only` output, timing lines aside, is identical before
and after on the `argc_argv*`, `atexit-1`, `github_1583_argv_smt_symex_guard`, `github_10239`,
`github_10382` and `00_big_endian_01` inputs (also with `--argv-max-args 2`), and on `argc_argv`
with `--no-library`, which reaches the static-destructors write (the C library otherwise defines the
symbol first). The change is behaviour-preserving, so no new test fails when it is reverted. Not
run: SV-COMP, other solvers.

## 103. The symex snapshot symbol takes an IREP2 type directly (2026-12-03)

`goto_symext::materialise_old_snapshot` migrated the snapshotted value's type back to a legacy
type, followed it with `namespacet::follow(typet)`, stored that, and read the IREP2 form back
through `migrate_symbol_type`. It now follows the IREP2 type with `namespacet::follow(type2tc)`,
stores it through `symbolt::set_type(type2tc)` and uses it for the `symbol2tc`.

For a non-symbol type both paths store `migrate_type(migrate_type_back(t))` against `t`; for a
symbol type, `migrate_type(migrate_type_back(tag.get_type2()))` against `tag.get_type2()`. These
are equal wherever `migrate_symbol_type`'s round-trip assertion holds. A temporary check comparing
the two forms ran over the 529 regression tests that use `__ESBMC_old`, `--partial-order` or
witness validation: 387 calls (signedbv, unsignedbv, pointer, struct, array), no divergence. None
of them reached the function with a symbol type.

The change is behaviour-preserving, so no new test fails when it is reverted. Storing `uint64`
instead fails 42 of those tests (38 `partial_order_*` tests in `esbmc-unix`, `github_11230{,_fail}` and
two `github_4219_old_in_forall*` contract tests), so the stored type is pinned.
`witnesses_validate/reachsafety-correctnesswitness/github_10853_fail` fails identically on
unmodified master with Z3. Not run: SV-COMP, other solvers.

## 104. The contract checking wrapper reads the function type from IREP2 (2026-12-04)

`code_contractst::generate_checking_wrapper` read the original function's legacy `code_typet`,
followed a symbol return type with `namespacet::follow(typet)`, migrated it, followed the IREP2
form again, and stored the legacy type on `__ESBMC_return_value`. The call to the original
function migrated each legacy parameter type. Both steps now read `migrate_symbol_type` of the
function: the return type is followed once with `namespacet::follow(type2tc)` and stored through
`symbolt::set_type(type2tc)`, and the call arguments come from `code_type2t::arguments` and
`argument_names`, which the code-type arm of `migrate_type` fills from the same parameter types and
identifiers.

`--goto-functions-only` output, which is printed after the contract pass and shows each wrapper,
is identical before and after on the 562 inputs of `function_contract` and `python-contracts`, and
so is the full output, counterexamples included, of the 243 `_fail` tests among them (process ids
in abort messages aside).

The legacy form of `__ESBMC_return_value`'s type is now `migrate_type_back` of the IREP2 type. A
temporary probe compared it with the old stored type on the same 562 inputs: equal under `==` in
all 426 calls, and under `full_eq` in 193. The other 233 differ only in comment attributes IREP2
does not carry: `#cpp_type` on a `void` (225) or `bool` (3) return type, and `#location` on a
struct and its components (5). So `--output-goto` binaries differ for those inputs; the verification
output above does not.

The change is behaviour-preserving, so no new test fails when it is reverted. Dropping the
`follow` fails 5 struct-return tests (`enforce_return_struct_*`, `struct_return_*`); reversing
the argument order fails 68 `function_contract` tests. Run: `function_contract` (480),
`python-contracts` (91), the contract tests in `loop-invariants` (5), `esbmc` and `z3` (2), and
1017 unit tests, all passing. Not run: SV-COMP, other solvers, the rest of `loop-invariants`.

## 105. The exception-state globals take IREP2 directly (2026-12-04)

`create_exception_state_symbols` built the six `__ESBMC_exc_*` globals' types, their zero values
and the three extern handler-function types as legacy nodes and stored them through
`symbolt::set_type(typet)` / `set_value(exprt)`. It now builds the IREP2 types (`get_bool_type()`,
`size_type2()`, `pointer_type2tc(get_empty_type())`, a no-argument `code_type2tc`) and stores
`gen_zero(type2tc)`. `remove_exceptions`' `init_globals` migrated each global's type back only to
call the legacy `gen_zero` and migrate the result forward; it now calls `gen_zero(type2tc)`.

`--goto-functions-only` output is identical before and after on 387 inputs (the 190
`try_catch` tests, 47 other C++ tests that throw, and 150 Python tests that raise or catch), and
`--symbol-table-only` on the 150 Python inputs, 7 of which list the globals (temporary directory
names and pointer-valued temporary names aside).

The change is behaviour-preserving, so no new test fails when it is reverted. Seeding the globals
with `gen_one` fails 181 of the 190 `try_catch` tests; storing `gen_one` as the symbol value, which
`intrinsic_init_thread_local` reads for each spawned thread, fails 10 of the 17 threaded exception
tests. Run: `esbmc-cpp/try_catch` (190), the 197 other inputs above (all pass except four Python
tests that exceed a 60 s cap with identical GOTO), and 1017 unit tests. Not run: SV-COMP, other
solvers, the full suite.

`make_exception_storage` still stores a legacy type and value: the legacy `gen_zero` returns nil
for a symbol type (and a struct with a nil member for a symbol-typed member), where
`gen_zero(type2tc)` aborts, so switching it needs the thrown types followed first.

## 106. The `--assign-param-nondet` temporaries take IREP2 types directly (2026-12-04)

`assign_params_as_non_det` built the types of its two temporaries as legacy nodes: `p#temp` from the
legacy pointer parameter's subtype, followed one level through the tag symbol's `get_type()`, and
`p#temp_bool` as `bool_typet()`. `get_default_symbol` now takes a `type2tc`: the pointee comes from
the IREP2 pointer subtype the pass already reads, followed one level through the tag symbol's
`get_type2()`, and the flag is `get_bool_type()`. The IREP2 form of both symbols is unchanged,
since the tag symbol's `get_type2()` is `migrate_type` of the same legacy type the old path stored.

`--goto-functions-only`, `--symbol-table-only` and the full verification output are identical
before and after, timing lines aside, on `github_2083_1` and on probes with `int *`, `struct *`,
`union *`, a self-referential struct, `int **`, `const char *`, an array parameter, `enum *`,
`double *`, `_Bool *`, `void *`, a function pointer and, in C++, class, derived-class, template
and reference parameters. The legacy form of `p#temp`'s type is now `migrate_type_back` of the
IREP2 type, so it lacks attributes IREP2 does not carry: `#location`, a union's natural
`alignment`, and a C++ class's `methods`, `access` and `is_vtptr`. `--output-goto` binaries differ
for those inputs; reloading them gives the same verification output. No test pins that difference.

`assign_param_nondet_ptr_{struct,int}` pin the temporaries' types in the GOTO dump: dropping the
follow fails the struct test, typing the flag as `int` fails both, and typing `p#temp` as the
pointer fails the int test. Before this, no test reached the pointer branch of the pass.

Not changed: on master the guard `IF !p#temp_bool` is inserted before the flag's `DECL` and
assignment, so it reads the flag before it is declared. That is the pass's instruction order, not
its types, and is left for a separate fix.

Not run: SV-COMP, other solvers, the full `-L esbmc` suite.

## 107. The CBMC reader's rounding mode and the symex guard symbol take IREP2 (2026-12-04)

`read_cbmc_goto_object` defined `c:@__ESBMC_rounding_mode`, when no earlier step had, with the
legacy `int_type()` and `gen_zero(int_type())`. It now stores `int_type2()` and
`gen_zero(int_type2())`, which is what `migrate_type` / `migrate_expr` produced from those inputs,
and drops the `expr_util.h` include it no longer uses. The `reachability_treet` constructor stored
the `execution_statet::guard_execution_name` symbol's type as `bool_typet()`; it now stores
`get_bool_type()`.

Under the driver the rounding-mode branch is not reached: `synthesize_cprover_additions` defines
the symbol first, and `--no-cprover-additions` stops at "main symbol not found". The
`read_cbmc_goto_object` unit test calls the reader with no C frontend, and now checks the type
(IREP2 and legacy views) and the zero value. Storing `gen_one` or `uint_type2()` fails it; on
master the `gen_one` mutant passed, since the test checked only the type id.

Nothing reads the guard symbol's stored type: `execution_statet::get_guard_identifier` builds its
`symbol2tc` with `get_bool_type()`, and storing `get_uint_type(32)` instead changes no verdict on
the 856 `esbmc` and `esbmc-unix` tests that create a thread. No test pins it, as in §100.

Run with Z3: unit (1019), `goto-transcoder` (470), `cbmc` (268), and the 856 threaded tests, all
passing except `github_6831_smt_during_symex_{crash,safe}`, which request Bitwuzla (not built
here) and give the expected verdicts with Z3 before and after. Not run: SV-COMP, other solvers,
the full suite.

## 108. Seven symbol-type reads in goto-programs and symex take the stored IREP2 form (2026-12-04)

Seven sites read a symbol's legacy type only to migrate it forward: `lower_longjmp`'s `global`,
`remove_exceptions`' `mk_global`, its two `direct_base_offset` lookups of a derived class's tag
and its vtable symbol, `intrinsic_init_thread_local`'s left-hand side, and
`execution_statet::partial_order_exit`'s read of `__ESBMC_pthread_end_values`. They now call
`migrate_symbol_type`, which returns the stored `get_type2()` and, in an asserting build, checks
that it survives the legacy round trip. When the legacy form was written last, `get_type2()` is
`migrate_type(get_type())` by construction; when the IREP2 form was, the two agree wherever that
round trip is stable.

A temporary probe compared `migrate_type(get_type())` with `get_type2()` at each site over 614
regression inputs (`longjmp` users, `__thread` users, `--partial-order` tests, `try_catch` and the
other C++ tests that throw): 7 261 calls, every site reached (`longjmp` 64, `mk_global` 1 392,
derived-tag lookups 239, vtable 20, thread-local seed 5 029, end values 517), no mismatch. The full
verification output of the same inputs matches master, aside from timing lines, witness UUIDs, the
order of `--parallel-solving` log lines, and four inputs that hit a 60 s cap on master's run but
not on this one.

`thread_local_struct_seed{,_fail}` pin the per-thread seed of a struct-typed `__thread` global with
a non-zero initialiser, which the existing `int`-typed tests did not: skipping the seed fails the
first, and seeding with zero fails the first and makes the second pass.

Not changed: `intrinsic_init_thread_local` still reads the initial value from the legacy
`get_value()` and falls back to the legacy `gen_zero`, which returns nil for a symbol type where
`gen_zero(type2tc)` aborts (the same blocker as `make_exception_storage`, §105).

Not run: SV-COMP, other solvers, the full suite.

## 109. The CBMC static-init zero value reads the stored IREP2 symbol type (2026-12-04)

`cbmc_static_init_value` in `esbmc/parseoptions/goto_program.cpp` built the zero value of a
global without an initialiser from `migrate_type(sym.get_type())`. It now calls
`migrate_symbol_type(sym)`, as the other symbol-type reads do. `base_type` resolves symbol types in
the copy, so the stored type is not modified.

The 392 `goto-transcoder/cbmc*` tests and the `github_2175*` and `goto_binary*` tests pass. Giving
the zero value a fixed `uint8` type instead fails one `goto-transcoder/cbmc*` test, so no new test.
The `is_code()` and `is_empty()` filters above still read the legacy type.

## 110. Contract parameter types come from the function's IREP2 code type (2026-12-04)

Six sites in `contracts.cpp` read a function's parameters from the legacy `code_typet` and migrated
each argument type: `instantiate_target`, the pointer-field and pointer-deref assigns snapshots,
`generate_replacement_at_call` (the clause substitution and the pointer-havoc loop) and
`add_pointer_validity_assumptions`. They now read `argument_names`, `arguments` and
`argument_base_names` of `migrate_symbol_type(func)`. `migrate_type` of a code type builds exactly
those three vectors from the legacy argument identifiers, types and `#base_name`, and only a legacy
`pointer` migrates to `pointer2t`, so `is_pointer_type` replaces `is_pointer()` with no change.

The `--goto-functions-only` output of all 480 `function_contract` tests is identical before and
after. Run with Z3: `function_contract` 480/480, unit 1033/1033.

Mutation check: typing the `instantiate_target` symbol as `uint8` changes 5 dumps; matching `this`
against another name in the receiver branch changes 4. Typing the `generate_replacement_at_call`
clause-substitution symbol as `uint8` changes no verdict (`replace_symbol_in_expr` does not depend
on it), but aborting there fails tests, so the site is reached and the read is not pinned by type.
No new test: the existing suite pins the behaviour.

Not changed: `havoc_function_parameters` has no caller and was left alone. Five sites that pass
the legacy `argumentst` on to helpers (`fresh_param_index` and the `is_fresh` separation code,
around the `__ESBMC_old` region snapshot) still read legacy types.

Not run: SV-COMP, other solvers, the full suite.

## 111. The callsite helpers and `declare_call_result` read the IREP2 code type (2026-12-05)

Section 110 left the sites that pass the legacy `argumentst` to helpers. They now take the
`code_type2t` of `migrate_symbol_type(func)`: the `__ESBMC_old` callsite snapshot loop,
`find_callsite_is_fresh_extent`, `fresh_param_index`, `is_fresh_separations` and
`lower_is_fresh_in_requires`. `declare_call_result` reads `ret_type` of the same type instead of
migrating `return_type()`. `migrate_type` of a code type builds `arguments`, `argument_names` and
`ret_type` from the same legacy fields, and `is_pointer_type` replaces `is_pointer()`.

The `--goto-functions-only` output of all 480 `function_contract` tests is identical before and
after (8 of them abort identically in both builds). Run with Z3: `function_contract` 480/480.

Mutation check: inverting the pointer test in `is_fresh_separations` fails 9 tests. Aborting at the
`declare_call_result` read fails 106, so the site is reached, but typing its result `uint8` fails
none: no test pins that type. No new test.

Not changed: `havoc_function_parameters` has no caller, and a type mutation there fails nothing,
so it keeps the legacy read.

## 112. `--assign-param-nondet` reads the function's IREP2 code type (2026-12-05)

`assign_params_as_non_det::runOnFunction` tested `get_type().is_code()` and walked the legacy
`code_typet::arguments()` only to read each `#identifier`. It now takes
`migrate_symbol_type(*fn_sym)` and iterates `argument_names` of the `code_type2t`, which
`migrate_type` fills from the same identifiers.

The `--goto-functions-only` output of the three tests that use `--assign-param-nondet`
(`assign_param_nondet_ptr_int`, `assign_param_nondet_ptr_struct`, `github_2083_1`) is identical
before and after. Run with Z3: those three pass, unit 1026/1026.

Mutation check: skipping every parameter after the symbol lookup fails 2 of the 3 tests. No new
test: the existing tests pin the behaviour.

Not changed: `add_restrict_assertions.cpp` still reads the legacy type, because `#restricted` is
kept only on the legacy pointer type.


## 113. `recover_va_list_args` reads the function's IREP2 code type (2026-12-05)

The formal-parameter exclusion in `goto_symext::recover_va_list_args` walked the legacy
`code_typet::arguments()` to compare each `#identifier` with the va_list operand. It now takes
`migrate_symbol_type(*fsym)` and compares `argument_names` of the `code_type2t`.

Run with Z3: the 16 `github_10973*` and `github_9763*` tests pass, unit 1034/1034.

Mutation check: no existing test pinned the parameter exclusion (never matching a parameter
passed all 16). The new `github_10973_va_param` passes `va_list` as a parameter of a variadic
function that has its own `bad` argument; with the exclusion disabled it fails with a
non-NUL-terminated `%s` report, and it passes with the real code.

## 114. "Is this symbol a function" tests read the IREP2 symbol type (2026-12-05)

Six `symbol.get_type().is_code()` tests in goto-programs now read `is_code_type(migrate_symbol_type(sym))`:
`partial_order_scope`, `static_race_check` (the shared-global filter), `frame_enforcer` (global
collection), `goto_loop_invariant` (the same-named-local scan), and two in `builtin_functions`
(`throws` over function symbols, the function-lookup type check). `typet::is_code()` is `id() == "code"`,
and `migrate_type` turns exactly the legacy `code` type into `code_type2t`, so the predicates agree.

Run with Z3: unit 1034/1034, `loop-invariants` 170/170, and the `partial_order`, race and frame tests
pass except `partial_order_rounds_array_index{,_fail}`, which need `--bitwuzla` (not built here).

Mutation check: inverting all six predicates fails `partial_order_github_10296_assert_join` and
`partial_order_github_10296_counter`, so the `partial_order_scope`/`static_race_check` reads are pinned;
the other four sites were not shown to be pinned individually. No new test.

Not changed: the `#atomic` reads beside the `static_race_check` site stay legacy, since the flag is kept
only on the legacy type.

Not run: SV-COMP, other solvers, the full suite.

## 115. Function-symbol tests in goto-convert and contracts read the IREP2 type (2026-12-05)

Seven `symbol.get_type().is_code()` tests now read `is_code_type(migrate_symbol_type(sym))`:
`goto_convert_functions` (the function list and the native-call lookup), `goto_convert` (the
`code_decl` skip), `mark_decl_as_non_det` (an assertion), and three in `contracts.cpp` (the
function-by-name lookup, the wrapper's `goto_functiont::type`, and the parameter-extent walk).
`typet::is_code()` is `id() == "code"`, which `migrate_type` maps to `code_type2t` and nothing else.

Evidence, Z3: `--goto-functions-only` output (timing lines excluded) is identical before and after on
550 programs (`esbmc/*`, `function_contract/*`, `python/*` main files); `function_contract` 480/480
and unit tests 1034/1034 pass. In the `esbmc` label run, capped at 10 minutes, the only six failures
need `--bitwuzla` or `--boolector`, which this build lacks.

Mutation check: inverting the two `goto_convert_functions` and the `goto_convert` predicates stops
the build at the Python library conversion; inverting the three `contracts.cpp` predicates fails
`function_contract` tests. No new test.

Not changed: `goto_convert.cpp`'s `return_type().id() != "constructor"` test and the `#`-flag
reads, which exist only on the legacy type. Not run: SV-COMP, other solvers, the full suite.

## 116. Four more function-symbol tests read the IREP2 type (2026-12-05)

Four `get_type().is_code()` tests now read `is_code_type(migrate_symbol_type(sym))`:
`add_restrict_assertions` (function-symbol filter), `goto_convert` (the constructor-call callee
check), and two in `contracts.cpp` (the `original_func` guard and the static-global scan).

Evidence, Z3: `--goto-functions-only` output (timing lines excluded) is identical before and after
on 121 programs (`esbmc/restrict*`, `function_contract/*`); `function_contract` and `restrict`
tests 489/489 and unit tests 1036/1036 pass.

Mutation check: inverting the four predicates fails 9 of 489 `restrict`/`function_contract` tests
and 1 of 39 `esbmc` C++ tests. No new test.

Not changed: the `read_bin_goto_object` and `read_cbmc_goto_object` sites, which test symbols read
from foreign goto binaries before an IREP2 form is guaranteed. Not run: SV-COMP, other solvers, the
full suite.

## 117. Two symex symbol-type tests read the IREP2 type (2026-12-05)

`memory_alloc.cpp` (the `tag-` struct lookup) now reads `is_struct_type(migrate_symbol_type(*sym))`
and `execution_state.cpp` (the pointer-symbol test in the race-target walk) reads
`is_pointer_type(migrate_symbol_type(*symbol))`. `migrate_type` maps `"struct"` to `struct_type2t`
and `"pointer"` to `pointer2t` and nothing else.

Evidence, Z3: unit tests 1036/1036 and the 24 `esbmc` thread/malloc regressions pass.
`--goto-functions-only` runs before symex and cannot see these sites; the verdicts are the evidence.

Mutation check: inverting both predicates fails the `esbmc` thread tests (5 of the first 5 reported
failures shown; the run was cut at 30 s per test). No new test.

Not changed: the same `id() == "struct"` tests in `destructor.cpp` and `remove_exceptions.cpp`, and
the `is_bool()` test in `ld-frontend/property_encoder.cpp`. Not run: SV-COMP, other solvers, the full
suite.
## 117. The Python `hasattr` method lookup reads the IREP2 type; three sites that must not (2026-12-05)

`class_has_method` in `python_builtins.cpp` tests `method->get_type().is_code()` on a looked-up
method symbol; it now reads `is_code_type(migrate_symbol_type(*method))`. Both test for the code
type, so behaviour is unchanged.

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 4788
programs (`esbmc/*`, `function_contract/*`, `cbmc*/*`, `python/*` main files), apart from clang AST
pointer addresses in error text; unit tests 1036/1036; the 47 `hasattr`-related Python tests pass.
Negating the predicate fails `github_8457_hasattr_method` and `github_8457_hasattr_method_fail`.
No new test: those two already pin both verdicts.

Sites tried and dropped: `read_bin_goto_object.cpp` (`declare_empty_function`) and two in
`esbmc/parseoptions/goto_program.cpp` (`cbmc_static_init_value`,
`warn_undefined_external_symbols`) run on every symbol of a CBMC-produced binary before
conversion. `migrate_symbol_type` aborts there with `Unexpected type: integer` on a CBMC-only type,
which turned 87 more `goto-transcoder` tests into failures. These tests must keep the legacy
`is_code()` until the binary reader has converted the types. The same applies to any
`is_code()` test that runs on a symbol table read from a CBMC binary.

## 118. Two more symbol-type tests read the IREP2 type (2026-12-05)

`warn_undefined_external_symbols` (esbmc driver) and `class_has_method` (Python builtins in
goto-symex) now test `is_code_type(migrate_symbol_type(sym))` instead of `get_type().is_code()`.

Evidence, Z3: unit tests 1036/1036, `regression/cbmc` 307/307, `github_1424*`, `hasattr` and
`github_6739*` Python tests 17/17. Inverting the two predicates fails `github_1424` and
`github_1424_fail` (2/2) and `github_8457_hasattr_method{,_fail}` (2/15 of the hasattr set).

Not changed: `cbmc_static_init_value`'s `is_code()`/`is_empty()` test, which no regression test
pins (inverting it left `regression/cbmc` green), so a migration there would be unverified.

§117 lists `warn_undefined_external_symbols` among the sites that abort on a CBMC binary. With this
change alone, `regression/goto-transcoder` passes 486/489 locally; the 3 failures
(`cbmc_deref_array`, `cbmc_fpclassify`, `cbmc_modf`) fail on master too.
Not run: SV-COMP, other solvers, the full suite.

## 119. Extern-variable and library-pruning tests read the IREP2 symbol type (2026-12-05)

Two `get_type().is_code()` tests in `cprover_library.cpp` now read
`is_code_type(migrate_symbol_type(sym))`: the doomed library-function scan and the extern-variable
nondet initialisation. This change also covered `warn_undefined_external_symbols` in
`goto_program.cpp`, which §118 migrated first. The library scan runs on contexts built by the
frontends and the ESBMC-written C library binary, never on a CBMC goto binary.

Evidence, Z3: `--goto-functions-only` output (timing lines excluded) is identical before and after
on 289 programs (`esbmc/*` main files); unit tests 1036/1036 pass; `esbmc` regressions
`0*` and `github_1[0-9]*` pass except tests that need `--boolector` and `github_11421_fail`,
`github_1172-3`, which fail identically without the change.

Mutation check: negating the `warn_undefined_external_symbols` predicate fails `github_1424` and
`github_1424_fail`; negating the extern-initialisation predicate fails many `esbmc` tests. Negating
the doomed-function scan changed no test: it only decides which unreachable library functions are
pruned, so it is not pinned by behaviour. No new test.

Not changed: `goto_program.cpp`'s CBMC-additions test (`sym.get_type().is_code()` before the
`code_typet` downcast), which can see CBMC-only types. Not run: SV-COMP, other solvers, the full suite.

## 120. Main-symbol lookup reads the IREP2 symbol type (2026-12-06)

The two `s->get_type().is_code()` tests in the main-symbol lookup of `clang_c_main.cpp` now read
`is_code_type(migrate_symbol_type(*s))`. The lookup runs on contexts built by the clang frontend,
never on a CBMC binary, so the `migrate_symbol_type` abort recorded in §119 does not apply.

Evidence, Z3: `--goto-functions-only` output (timing lines and addresses excluded) is identical
before and after on 289 programs (`esbmc/*` main files); unit tests 1044/1044 pass; the 50
`esbmc` regressions that pass `--function` or `--main` pass (`realloc20`, a THOROUGH test, not run).

Mutation check: negating the predicate fails 43 of those 50 tests. No new test.

Not changed: the `initialization()` test at `clang_c_main.cpp:50`, which needs the legacy type
attribute. Not run: SV-COMP, other solvers, the full suite.

## 121. The Python misaligned-self check reads the IREP2 symbol type (2026-12-06)

`refuse_misaligned_self_calls` in `converter_class.cpp` selects function symbols with
`is_code_type(migrate_symbol_type(s))` instead of `s.get_type().is_code()`. The symbol table is
built by the Python frontend, never read from a CBMC binary (§117).

Evidence, Z3: `--goto-functions-only` output is identical before and after on 300 Python programs
(`python/*/main.py`); unit tests 1044/1044; `regression/python` class, global, static, self, init,
inherit, method and module tests pass 140/142 (the two failures, `class10` and `class12`, need
`--bitwuzla`). Negating the predicate fails `github_8408_later_base_unsupported`. No new test.

Not changed: the static-initialisation loops in `python_converter.cpp` and
`ld-frontend/ir_gen/ld_converter.cpp`. Negating the Python one changed no verdict, so it is
unpinned. The LD frontend was not built, so that site is unverified. Not run: SV-COMP, other
solvers, the full suite.

## 122. Two Python converter symbol-type tests read the IREP2 type (2026-12-06)

`called_function` in `converter_class.cpp` and the module-function lookup in `converter_symbols.cpp`
now test `is_code_type(migrate_symbol_type(sym))` instead of
`get_type().is_code()`. These run on the Python frontend's own context, never on a CBMC binary.

Evidence, Z3: `--goto-functions-only` output (timing lines, addresses and the random
`esbmc-python-astgen-*` directory excluded) is identical before and after on 400 `python/*` programs
matching class/self/method/func/import/module/attr; the one remaining difference
(`function_value_lambda_caller_shadow_fail`) also differs between two runs of the unchanged binary.
Unit tests 1044/1044; 392 of 394 Python regressions matching
`self|method|alias|misalign|module_func|function_value` passed with none failing (the run hit its 500 s
cap before the last two reported).

Mutation check: negating the predicates fails `github_8408_later_base_unsupported`
(1 of 63 `github_8408|7546|8492` tests), which pins the `called_function` site. The module-function
lookup is not pinned by a test of its own. No new test.

Not run: SV-COMP, other solvers, the full suite.

## 123. Seven Python function-symbol lookups read the IREP2 type (2026-12-07)

Seven `get_type().is_code()` tests on looked-up function symbols now read
`is_code_type(migrate_symbol_type(*sym))`: two in `converter_funcdef.cpp` (the returned-function-pointer
check and `shared_signature`), three in `function_call/builder.cpp`, one in `python_lambda.cpp` and one in
`list_type_inference.cpp`. These run on the Python frontend's own context, never on a CBMC binary (§117).

Evidence, Z3: `--goto-functions-only` output is identical before and after on 500 `python/*` programs
(function, lambda, list, call and module tests) after masking pointer-derived names and the astgen
directory; one program (`github_5444_dictcomp_list_param_fail`) differs only in comprehension-variable
numbering, which also differs between two runs of the unchanged binary. Unit tests 1049/1049; 187 of 188
Python regressions matching `lambda|callback|higher|function_value|hasattr|github_8408` pass, none fail
(the last, `github_10672_lambda_split`, was cut by the 10-minute cap).

Mutation check: inverting all seven predicates fails 61 of 208 `lambda|higher|function_value|hasattr|
github_8408|list_comp|callback` tests. Individual sites were not shown to be pinned separately. No new test.

Not changed: `python2goto.cpp`'s two `is_code()` filters, which run over the whole context while writing a
goto binary. Not run: SV-COMP, other solvers, the full suite.

## 124. Two Python function-pointer call tests read the IREP2 type (2026-12-07)

The two `var_symbol->get_type().subtype().is_code()` tests in the indirect-call path of
`get_function_call` (`converter_funcall.cpp`) now read
`is_code_type(to_pointer_type(migrate_symbol_type(*var_symbol)).subtype)`. Both sit under the enclosing
`var_symbol->get_type().is_pointer()` guard, so the pointer cast is total and the result is unchanged.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 160 `python/*` programs
(lambda, callback, higher-order, function-value, function-pointer, hasattr) after masking timings,
pointer-derived names and the astgen directory. Unit tests 1050/1050; 72 of 73 Python regressions matching
`function_value|func_ptr|lambda|callback|higher` pass, none fail (the last was cut by the 9-minute cap).

Mutation check: inverting both predicates fails `function_values`, `function_values_fail`, `lambda11`,
`lambda14`, `lambda15` among others; the restored file passes these four. No new test.

## 125. Two Python function-pointer symbol tests read the IREP2 type (2026-12-07)

`resolve_lambda_call_result_type` in `converter_stmt.cpp` and `try_indirect_variable_call` in
`function_call/expr.cpp` tested `get_type().is_pointer()` and `subtype().is_code()` on a looked-up
variable symbol. Both now migrate the symbol type once and test `is_pointer_type` and
`is_code_type(to_pointer_type(...).subtype)`. The guards are kept, so the short-circuit order is
unchanged. These run on the Python frontend's own context (§117).

Evidence, Z3: `--goto-functions-only` output is identical before and after on 224 `python/*` programs
(lambda, callback, higher-order, function-value, hasattr, decorator, closure) after masking the random
astgen directory in `__file__` and pointer-derived names; `function_value_lambda_caller_shadow_fail`
differs only in a pointer-derived name, as it does between two runs of the unchanged binary. Unit tests
1050/1050; 221 of 222 Python regressions matching `lambda|callback|higher|function_value|hasattr|
decorator|closure` reported passed with none failing (the last was cut by the 9-minute cap).

Mutation check: inverting the `converter_stmt.cpp` predicate changes the GOTO of 16 programs but no
existing test verdict. New test `lambda_call_result_type_wide_int` (a lambda result above 2^53 compared
exactly) fails under that mutation, because the result variable becomes `double`. Inverting the
`expr.cpp` predicate changed neither GOTO output on those 224 programs nor any verdict, so that site is
not pinned by a test and was not shown to be reachable by the inputs tried.

Not run: SV-COMP, other solvers, the full suite.

## 126. Four Python class-symbol struct tests read the IREP2 type (2026-12-07)

Four `get_type().is_struct()` tests on a looked-up `tag-<class>` symbol now read
`is_struct_type(migrate_symbol_type(*sym))`: `make_enum_member_struct_expr` (`converter_class.cpp`), the
stored-attribute scan in `converter_funcdef.cpp`, the class lookup in `function_call/expr.cpp` and the
attribute-type lookup in `function_call/builder.cpp`. The guards and short-circuit order are unchanged; the
struct components are still read through the legacy type after the test. These run on the Python
frontend's own context (§117).

Evidence, Z3: `--goto-functions-only` output is identical before and after on 352 of 400 `python/*`
programs (class, enum, self, attribute, inherit, init) after masking the astgen directory and
pointer-derived names; the other 48 (dataclass, deque, getitem and similar) differ between two runs of the
unchanged binary, and none of them differs more under the change. Python regressions matching
`enum|class[0-9]|inherit|self|dataclass_post` pass 146 of 148; `class10` and `class12` need `--bitwuzla` (§121).

Mutation check: inverting the four predicates fails `harness_enum_eq`, `harness_enum_eq_fail`,
`irep2_only_class_attr_append`, `irep2_only_class_attr_append_fail` and `tagged_attr_store_nested`, which
pass on the real change. The `converter_funcdef.cpp` site was not shown to be pinned on its own. No new test.

Not run: SV-COMP, other solvers, the full suite.

## 127. Four more Python struct-type tests read the IREP2 type (2026-12-08)

Four `get_type().is_struct()` tests now read `is_struct_type(migrate_symbol_type(...))`: the constructor
presence-flag clear in `clear_presence_flags` and the two attribute-owner scans over every `tag-` symbol in
`converter_expr.cpp`, and the struct resolution of a symbol-typed receiver in `converter_binop.cpp`. Guards
and short-circuit order are unchanged; the struct components are still read through the legacy type.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 353 of 400 `python/*`
programs (class, enum, self, attr, inherit, dataclass, getitem, binop) after masking timings, the astgen
directory and pointer-derived names; the other 47 (dataclass, deque, getitem and similar) differ between two
runs of the unchanged binary. Python regressions matching `enum|class[0-9]|inherit|dataclass_post|binop`
pass 134 of 136; `class10` and `class12` need `--bitwuzla` (§121).

Mutation check: inverting the predicates fails `github_3305` (scan in `converter_expr.cpp`) and
`contains_dunder` (`converter_binop.cpp`). The `dataclass_*` tests reach the second scan but pass either way,
and no test reached `clear_presence_flags` in a probe over `python/*` with `--goto-functions-only`, so those
two sites are not pinned by a verdict. No new test.

Not run: SV-COMP, other solvers, the full suite.

## 128. Five Python list-query pointer tests read the IREP2 type (2026-12-08)

Five `get_type().is_pointer()` tests on looked-up symbols in `python-list/list_query.cpp` now read
`is_pointer_type(migrate_symbol_type(*sym))`: the two operand tests in the `__ESBMC_list_set_eq` call of
`python_list::compare`, and the element-argument test in the count, index and index-range builders. The
`type_utils::is_char_storage(...subtype())` half of the element tests still reads the legacy type after the
guard. These run on the Python frontend's own context (§117).

Evidence, Z3: `--goto-functions-only` output is identical before and after on 371 of 400 `python/*`
programs matching `list|set` after masking timings and the astgen directory; the other 29 differ in
pointer-derived temporary names, and the same 29 differ between two runs of the unchanged binary. Unit tests
1050/1050; 76 of 78 Python regressions matching `list_index|list_count|list_eq|list_remove|list_contains|
list_find|set_eq|list_ne|list_cmp` pass. The two failures, `github_8090_list_eq_nested` and its `_fail`, need
`--bitwuzla`, which this build lacks; they fail the same way without the change (§121).

Mutation check: inverting all five predicates fails `set_equality_ops` (and the two Bitwuzla tests). The
element-argument sites were not pinned by any existing test. New tests `list_index_str_arg` (string element
searched by `index`, with and without a range) and `list_index_str_arg_fail` pass on the real change; under
the mutation `list_index_str_arg` reports a spurious failure.

## 129. Eight Python dict pointer-element tests read the IREP2 type (2026-12-07)

Eight `elem_symbol->get_type().is_pointer()` tests in `python-dict/dict_access.cpp` and
`python-dict/dict_methods.cpp` (key and value string-argument selection) now read
`is_pointer_type(migrate_symbol_type(*sym))`. The `subtype() == char_type()` half of each guard still reads
the legacy type, and guards and short-circuit order are unchanged.

Evidence, Z3: `--goto-functions-only` output is identical before and after on all 511 `python/*dict*`
programs once timing lines are masked; 37 differ between two runs of the unchanged binary and the two
that looked real (`github_5444_dictcomp_scope_fail`, `param_dict_tuple_comp_fail`) produce the same two
outputs before and after. 505 of the 511 `python/.*dict` regressions pass; six were not run to completion
(`dict23`, `nondet_dict_str_key_cap{,_fail}` are `THOROUGH`; `github_8947_nondet_dict_fn_fail`,
`typed_dict_defaultdict_fail`, `nondet_collection_size_str_dict` exceed 45 s on the unchanged binary on this
machine). Unit tests 1050/1050.

Mutation check: inverting the eight predicates fails `dict1`, `dict2`, `dict5` and `dict10` with a
`__ESBMC_list_try_find_index` argument type mismatch. No new test.

## 130. Eleven Python list-mutation type tests read the IREP2 type (2026-12-08)

Eleven `get_type().is_pointer()`, `is_struct()`, `is_array()` and `is_floatbv()` tests on looked-up symbols in
`python-list/list_mutation.cpp` now read `is_*_type(migrate_symbol_type(...))`. Guards and short-circuit order
are unchanged; the `subtype()` reads after the guards and the symbol-typed struct test (`follow`) still read
the legacy type.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 52 of 60 `python/*` list and
set programs after masking timings; the other 8 differ between two runs of the unchanged binary. Unit tests
1050/1050. Of 67 Python regressions matching `list_(append|insert|remove|extend|index|count)`, 60 pass, six
need `--bitwuzla` (not built here), and `list_extend_elem_size` does not finish within 280 s with or without
the change.

Mutation check: inverting all eleven predicates fails `list_index_str_arg{,_fail}`, `list_count_index`,
`list_index_valueerror`, `list_remove4` and `list_index_assign_slice_read`. No new test.

Not run: SV-COMP, other solvers, the full suite.

## 131. Fourteen Python symbol-type tests read the IREP2 type (2026-12-08)

Fourteen `get_type().is_pointer()`, `is_array()`, `is_signedbv()` and `is_unsignedbv()` tests on looked-up
symbols now read `is_*_type(migrate_symbol_type(*sym))`: `converter_funcall.cpp` (indirect-call guard),
`converter_expr.cpp` (enum class attribute test, attribute-owner pointer test), `converter_stmt.cpp` (numpy
storage-alias clear, numpy rebinding check, `del` attribute receiver), `string_handler.cpp` (two array
tests), `function_call/expr.cpp` (constant-int element test, indirect-variable pointer test),
`function_call/builder.cpp` (receiver class lookup, receiver pointer test), `numpy_nditer.cpp` and
`type_handler.cpp` (numpy view source). Guards and short-circuit order are unchanged; `subtype()` reads after
the guards still use the legacy type. These run on the Python frontend's own context (§117).

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 394 of 400
`python/*` programs (numpy, string, enum, class, lambda, callback, list, self) after masking timings,
addresses and the astgen directory; six outputs were too short to be informative. Unit tests 1050/1050.
Python and numpy regressions matching `nditer|numpy|enum|view|class[0-9]|_attr` pass in the 9-minute cap
(459 of 1380 reached); the only failures are `class10`, `class12`, `irep2_only_class_attr_append{,_fail}`, which
need `--bitwuzla` (not built here).

Mutation check: inverting all fourteen predicates fails `class1`..`class13`, `class_copy_*`, `ctor_str_*`
and `base_method_calls_child_attribute*` among others (38 failures in the first 159 reported tests); the
restored change passes those. Individual sites were not shown to be pinned separately. No new test.

Not changed: the `converter_stmt.cpp` array/pointer/nil guard at the `rhs.type().is_array()` test, because
`is_nil()` has no IREP2 counterpart on a symbol type. Not run: SV-COMP, other solvers, the full suite.

## 132. Six more Python symbol-type tests read the IREP2 type (2026-12-08)

Six legacy type tests on looked-up symbols now read `is_*_type(migrate_symbol_type(*sym))`:
`converter_stmt.cpp` (the `id() == "empty"` tuple-assignment guard, and the `is_array()`, `is_pointer()` and
`id() != "empty"` tests in the scalar-to-array incompatibility guard), `function_call/builder.cpp` (the
`id() == "struct"` tuple-variable test) and `class/python_class_builder.cpp` (the model-stub `id() == "struct"`
test). Guards and short-circuit order are unchanged; the `id().empty()` and `is_nil()` tests stay legacy because
a nil type has no IREP2 counterpart check to substitute. These run on the Python frontend's own context (§117).

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 250 of 250
`python/*` programs matching `tuple|class[0-9]|lambda|unpack|array|struct|dataclass|list_of` after masking
timings, addresses and temporary paths. Unit tests 1050/1050. 47 of 49 Python regressions matching
`tuple[0-9]|class[0-9]+|unpack` pass; `class10` and `class12` need `--bitwuzla` (not built here).

Mutation check: inverting the predicates fails `tuple4`, which the restored change passes. Not every site is
pinned individually. No new test. Not run: SV-COMP, other solvers, the full suite.

## 133. Six more Python symbol-type tests read the IREP2 type (2026-12-08)

Six legacy type tests on looked-up symbols now read `is_*_type(migrate_symbol_type(*sym))`:
`python_converter.cpp` (static-lifetime initialiser, `!is_code()`), `python2goto.cpp` (the two `is_code()` tests
that clear and restore function bodies), `python_adjust.cpp` (exception-base `tag` struct test),
`python-list/list_type_inference.cpp` (bound-name `is_code()` test) and `type/type_handler.cpp`
(`names_class_type`, `id() == "struct"`). Guards and short-circuit order are unchanged. The
`list_mutation.cpp` test that follows a `symbol` type through the namespace stays legacy.

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 398 of 400 `python/*`
programs (two outputs too short to be informative) after masking timings, addresses and temporary paths. Unit
tests 1052/1052. 71 of 73 Python regressions matching `exception_base|class[0-9]+|tuple[0-9]|list_index|global|raise`
pass; `class10` and `class12` need `--bitwuzla` (not built here).

Mutation check: inverting the four predicates in `python_converter.cpp`, `python_adjust.cpp`,
`list_type_inference.cpp` and `type_handler.cpp` fails `raise_lookup_error_instance_fail`; the restored change
passes it. The two `python2goto.cpp` sites were not mutated, and the sites are not pinned individually. No new
test. Not run: SV-COMP, other solvers, the full suite.

## 134. Two more Python symbol-type tests read the IREP2 type (2026-12-09)

In the attribute-read path of `converter_expr.cpp`, the union test (`is_array()` with a char-storage subtype) and
the struct-tag test (`id() == "struct"`) on a looked-up symbol's type now read `is_array_type` / `is_struct_type`
of the migrated symbol type, taking the pointer subtype from `to_pointer_type` when the symbol is a pointer. The
`typet` is still used for `reject_function_name_read`, `is_char_storage`, `to_struct_type` and `get_named_sub`;
those stay legacy.

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 2548 of the 10207
`regression/python/*` programs (every fourth), after masking addresses, temporary paths and timings. Unit tests
1052/1052. Python regressions matching `class|attr|exception_base|tuple|union`: 95 of 97 pass; `class10` and
`class12` need `--bitwuzla`, not built here.

Mutation check: inverting the struct test fails ten of those regressions (`class3`, `class5`, `class6`,
`class11`, `class13`, `attr_set_on_other_instance_fail` among them). Inverting the union test fails none, so
that site is not pinned by any test run here. No new test. Not run: SV-COMP, other solvers, the full suite.

## 135. One Python function-pointer subtype test reads the IREP2 type (2026-12-09)

In `function_call_expr::try_indirect_variable_call` (`function_call/expr.cpp`), the fallback that takes a call's
return type from a variable's pointee read `var_symbol->get_type().subtype().is_code()`. It now tests
`is_code_type(to_pointer_type(var_type).subtype)` on the migrated type already computed a few lines above. The
pointer guard is unchanged, and `to_code_type(...)` on the legacy type is still used for the return type.

Evidence, Z3: unit and build clean; Python regressions matching `lambda|callable|func_ptr|higher|closure`: 190 of
190 pass.

Mutation check: inverting the new test fails none of those 190, and a probe printed nothing for 292 Python
regressions mentioning `Callable` or `lambda` or for four hand-written programs (a function returned from a
function, a `Callable` parameter, a reassigned local, an attribute holding a function). The branch is not reached
by any test run here, so it is not pinned, and no test is added. Not run: SV-COMP, other solvers, the full suite.

## 136. Eleven Python pointer-subtype tests read the IREP2 type (2026-12-09)

Eleven `X.get_type().subtype() == char_type()` and `== bool_type()` tests, each already behind an
`is_pointer_type(migrate_symbol_type(X))` guard, now bind the migrated type once and compare
`to_pointer_type(t).subtype == migrate_type(char_type())` (or `bool_type()`): `dict_access.cpp` (four),
`dict_methods.cpp` (four), `list_set_ops.cpp` (one) and `list_mutation.cpp` (two, the `elem_size` choice and the
`None` element-pointer test). Legacy `operator==` ignores comments and `cpp_type` is unreflected on the IREP2
bitvector kinds, so a char spelled with `#cpp_type` compares as before. The `is_char_storage(...subtype())` and
`!= bool_type()` tests in `list_mutation.cpp` stay legacy: the first takes a `typet`, and the second shares its
condition with it.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 439 of 439 programs from
`regression/python` matching `dict|set|list|opt|none` (every fourth) after masking temporary paths and
pointer-valued names; one program (`param_dict_tuple_comp_fail`) differs only in a `compvar` counter that also
differs between two runs of the base binary. Unit tests 1054/1054. Python regressions matching `dict`: 405 of 405
reached pass within the 10-minute cap (525 total); matching `none|optional|set_|_set`, all pass except
`set_intersection_fail`, which needs `--bitwuzla` (not built here) and fails identically on the base binary.

Mutation check: inverting all eleven comparisons fails `dict15`, `dict18`, `dict19`, `dict34{,_fail}`,
`dict_function_value_assign` and others (20 of the first 216 dict tests). Inverting only `list_set_ops.cpp` fails
`github_10967_imported_class_set`; inverting only `list_mutation.cpp` fails `none4{,_fail}`, `list_assign_none`,
`github_9837_nonempty` and six more. Every file is pinned by existing tests, so no new test. Not run: SV-COMP,
other solvers, the full suite.

## 137. Seven Python char-storage pointee tests read the IREP2 type (2026-12-09)

`type_utils::is_char_storage` gains a `type2tc` overload: the type equals the migrated `char_type()` and its
`cpp_type` spelling is not `numpy_numeric` (§10 carries the spelling on both bitvector kinds). Seven
`is_char_storage(sym.get_type().subtype())` tests behind an `is_pointer_type(migrate_symbol_type(sym))` guard now
bind the migrated type once and pass `to_pointer_type(t).subtype`: `list_query.cpp` (three) and `list_mutation.cpp`
(four). The `!= bool_type()` test that shares one of those conditions moves with it. The legacy overload stays for
its other callers.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 330 of 330 programs from
`regression/python` matching `list|numpy|str|index|count|remove|insert` (every sixth), after masking temporary paths
and pointer-valued names; ten outputs were too short to be informative. Unit tests 1054/1054 plus the new case.
Python regressions matching `list_(index|count|remove|insert|append)|none` and similar: 236 pass, none fail.

Mutation check: no regression test reaches the `numpy_numeric` exclusion. Replacing it with `true` fails none of
825 `regression/numpy` tests run, and a hand-written program (a list holding an `int8` array) never gives a
pointer-to-`int8` element symbol. The overload is therefore pinned by a unit case in `irep2_type_roundtrip_test.cpp`
that compares it with the legacy overload on six types and fails with the exclusion removed. Not run: SV-COMP, other
solvers, the full suite.

## 138. Two Python array/pointer subtype tests read the IREP2 type (2026-12-09)

`string_handler::symbol_to_string` compared `symbol->get_type().subtype() == char_type()` behind an
`is_array_type(migrate_symbol_type(*symbol))` guard; it now compares `to_array_type(t).subtype` with
`migrate_type(char_type())`. `type_handler::scalar_array_element_type` tested the subtype of an array or pointer
symbol with `is_signedbv()`, `is_unsignedbv()`, `is_floatbv()`, `is_bool()` and `is_char_storage`; it now migrates
the symbol type once and applies the IREP2 predicates and the `type2tc` `is_char_storage` overload (§137) to the
array or pointer subtype. The function still returns the legacy subtype.

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 285 of 285
`regression/python/*` programs matching `numpy|str|array|view|slice|nditer` (every fourth), after masking addresses,
temporary paths and timings; 105 outputs were under 300 bytes. Unit tests 1055/1055. Python regressions matching
`numpy_.*array|str_|list_of|nditer|view`: 173 reached within the 9-minute cap, none fail.

Mutation check: inverting the `string_handler.cpp` comparison and the `type_handler.cpp` predicates fails none of 178
regressions run, and two hand-written programs (a list of numpy-array elements, a list of `list[int]` and `str`
subscripts) give the same GOTO output as the base binary. Neither site is pinned by a test here, so no test is added.
`symbol_to_string` is only called after `convert_to_string` has returned for a char-array expression type, which
makes its array branch hard to reach. Not run: SV-COMP, other solvers, the full suite.

## 139. Five Python `Any`-typed symbol tests read the IREP2 type (2026-12-09)

Five whole-type equality tests against `any_type()` on looked-up symbols now compare `migrate_symbol_type(*sym)` with
`migrate_type(any_type())`: `function_call/builder.cpp` (two: the contract-clause `Any` refusal and the receiver
`Any` test), `dynamic_type/dynamic_type_handler.cpp` (two: `declared_any` and the alias copy skip) and
`converter_stmt.cpp` (the declared-`Any` refusal in the dynamic-type spine check). `any_type()` is `void*`, which
migrates to a pointer to the empty type, so the IREP2 equality matches the legacy one. The `is_numeric_scalar_type`
and `is_string_type` tests beside the last site stay legacy.

Evidence, Z3: `--goto-functions-only --no-library` output is identical before and after on 204 of 204
`regression/python/*` programs matching `any|union|if|global|class|dyn|branch|loop` (every fifth), after masking
addresses, temporary paths and timings; 40 outputs were under 300 bytes. Unit tests 1055/1055. Python regressions
matching `any|clause|union|dyn_|dynamic_type_[a-c]`: 74 pass, none fail. `dynamic_type_branch_join_add` exceeds
120 s on the base binary too and was left out.

Mutation check: inverting the four `==`/`!=` tests fails `dynamic_type_elif_join`, `dynamic_type_elif_join_deep` and
`dynamic_type_float_tag_isinstance_param_fail` among the first 28 tests run. The restored change passes them. The
sites are not pinned individually. No new test. Not run: SV-COMP, other solvers, the full suite.

## 140. One Python numpy-string-array test reads the IREP2 type (2026-12-09)

`type_utils::is_string_type` gains a `type2tc` overload: an array of char storage, a pointer to char storage, or a
pointer to an array of char storage (§137's `is_char_storage` overload decides the element). The `typet` overload stays
for its other callers. `try_get_numpy_subscript_pointer_view_len` tested `is_string_type(source->get_type().subtype())`
on a numpy array symbol; it now migrates the symbol type once and applies the overload to the array or pointer element.

Evidence, Z3: `--goto-functions-only` output is identical before and after on 289 of 291 programs (every sixth
`regression/numpy` matching `len|view|str|slice`, every sixtieth `regression/python`), after masking temporary paths,
timings and pointer-valued names; the two others (`github_4671`, `math29_success`) differ only in `ESBMC_unpack_temp_<address>`
names. Unit tests 1056/1056 including the new `is_string_type` case, which compares the two overloads on nine types.
Numpy regressions matching `len|view|str_|slice`: 570 of 846 reached within the 9-minute cap, none fail.

Mutation check: inverting the element test in `converter_funcall.cpp` fails the new
`regression/numpy/string_array_row_len_success` (`len(s[0])` on `np.array(["ab", "cde"])`) and no existing test in the
sample. `string_array_row_len_fail` pins the same path with a wrong expected length. A first candidate, the constant-return
conditions in `get_function_constant_return`/`resolve_function_call`, was dropped: a marker placed in the migrated
predicate was not reached by about 1 700 `regression/python` programs or by hand-written forward-reference programs, so
those sites cannot be pinned by a test and stay as they are. Not run: SV-COMP, other solvers, the full suite.

## 141. Python numeric attribute and char-storage subtype tests read the IREP2 type (2026-12-09)

In `converter_expr.cpp`, the `.real`/`.imag`/`.numerator`/`.denominator` branch classified a symbol with
`is_signedbv()`, `is_unsignedbv()` and `is_floatbv()` on its legacy type; it now tests the migrated symbol type. The
char-storage test on an array attribute base read `symbol_type.subtype()`; it now reads
`to_array_type(value_type2).subtype`, which is the same element for both an array and a pointer to an array. The
legacy type is still used to build the result expression.

Evidence, Z3: 41 of 41 `regression/python/` tests matching `real|imag|numerator|denominator|union` pass.

Mutation check: forcing `is_int` to false passed all nine existing real/imag/numerator tests, so
`int_attr_numerator` (int `.numerator`, `.denominator`, `.real`, `.imag`) was added; it fails 1 of 6 properties under
that mutation and succeeds on the migrated code. `int_attr_numerator_fail` pins a false `.denominator` claim. The
char-storage site is not pinned by a test. Not run: SV-COMP, other solvers, the full suite, GOTO output diff against
a base binary.

## 142. The Python None-receiver guard reads the IREP2 type (2026-12-10)

`function_call_builder::raise_if_none_receiver` tested the receiver symbol's legacy type for a pointer, read the pointee
tag from the legacy `symbol` type, and passed the legacy type to `is_string_type`. It now migrates the symbol type once:
the pointer test, the pointee tag (`symbol_type2t::symbol_name`) and the `type2tc` `is_string_type` overload (§140) all
read that value. The guard still fires for exactly the same receivers.

Evidence, Z3: unit tests 1056/1056. Python regressions matching `none|optional|attr|Optional` and
`github_3001|class_copy_none|maybe_none`: all pass except `irep2_only_class_attr_append` and `_fail`, which need
`--bitwuzla` (not built here) and fail before reaching the change. `tagged_attr_store_nested` passes alone (135 s) and
was killed for memory when run in parallel.

Mutation check: no existing test pinned the `NoneType` guard, so four tests were added. Disabling the pointee-tag branch
fails `none_receiver_instance_fail`; replacing the string test with `true` turns `none_receiver_str_fail` into a false
VERIFICATION SUCCESSFUL. Not run: SV-COMP, other solvers, the full suite, GOTO output diff against a base binary.

## 143. The Python list-element size selection reads the IREP2 type (2026-12-10)

`python_list::get_list_element_info` compared the temporary element symbol's legacy type with the list-pointer type and
followed a `symbol` type through the legacy `namespace::follow` to test for a struct. It now compares the migrated
types and uses the `type2tc` `namespace::follow`, which returns a non-symbol type unchanged, so a direct struct and a
tag-referenced struct take the same branch as before. `type_byte_size` receives the followed `type2tc` directly.

Evidence, Z3: unit tests 1058/1058. The Python regressions matching
`list_append|append|nested_list|list_of|tuple` all pass except `irep2_only_class_attr_append{,_fail}`, which need
`--bitwuzla` (not built here). The new `list_append_tuple_elem_{success,fail}` append tuple (struct) elements and read
both fields back.

Mutation check: replacing the struct branch's `total_size` with 1 turns `list_append_tuple_elem_success` into
VERIFICATION FAILED. Disabling the branch entirely changes no verdict, because the generic path handles these elements;
so the branch's selection is not pinned, only its size. Not run: SV-COMP, other solvers, the full suite, GOTO output
diff against a base binary.

## 144. Four goto-programs symbol-type tests read the IREP2 type (2026-12-10)

`try_inline_pure_call` and `summarize_pure_call` tested `fsym.get_type().id() != "code"`; they now test
`!is_code_type(migrate_symbol_type(fsym))`. `resolve_class_type` (`destructor.cpp`) and the `std::bad_cast` lookup in
`remove_exceptions.cpp` tested a type symbol's legacy id for `"struct"`; they now test `is_struct_type(migrate_symbol_type(..))`.
The struct sites still read the legacy type afterwards, for `methods` and `bases`, which IREP2 struct types do not store.

Evidence, Z3: unit tests 1058/1058; `esbmc-cpp/destructors` and `esbmc-cpp/try_catch` 206/206; tests matching
`quantif|forall|exists|inline` 113/114. The one failure, `goto-transcoder/cbmc_kani_forall_tuple_fail` (Z3 error while
building the trace), fails identically on unchanged `origin/master`.

Mutation check: inverting the two `goto_sideeffects.cpp` predicates fails five `regression/z3/github_6154_*` tests.
Inverting the `destructor.cpp` and `remove_exceptions.cpp` predicates fails none of the 206 destructor and try/catch tests,
and a `catch (std::exception &)` handler for a failing `dynamic_cast<T&>` still passes under the mutation, so those two
sites are not pinned by any test and no test was added. Not run: SV-COMP, other solvers, the full suite, GOTO output diff.

## 145. The Python list-extend string test reads the IREP2 type (2026-12-10)

`python_list::build_extend_list_call` decided whether `other_list` is a string with `type().is_array()` /
`is_pointer()` and `is_char_storage(subtype())` on the legacy type. It now migrates the type once and applies
`is_array_type` / `is_pointer_type` with the `type2tc` `is_char_storage` overload (§137). The two branches below the test
still build legacy expressions and are unchanged.

Evidence, Z3: `list_extend_str_array{,_fail}` (array path, literal string) pass; the existing `list_extend*` tests that
use Z3 pass except `list_extend11_fail`, `list_extend_elem_size` and `dynamic_type_scalar_tag_list_extend`, which give no
verdict within 150 s on the unmodified source either, so they were not compared. Tests needing `--bitwuzla` were not run.

Mutation check: forcing the array arm of the test false makes both new tests report a function-call type mismatch
(array passed for pointer) instead of a verdict. The pointer arm is pinned by the existing `list_extend10{,_fail}`. Not
run: SV-COMP, other solvers, the full suite, GOTO output diff against a base binary.

## 146. The Python split call's array-to-pointer tests read the IREP2 type (2026-12-10)

`python_list::build_split_list` (runtime `__python_str_split` call) decided with `type().is_array()` whether to take the
base address of the receiver and of the separator literal. Both tests now apply `is_array_type` to the migrated type; the
address-of expressions are still built as legacy `exprt`.

Evidence, Z3: unit tests 1058/1058; 114 of 114 `regression/python/` tests matching `github_3560|split` pass (before the new pair), and the new pair plus `github_3560*`, `github_5110*` and `string-split*` pass 83 of 83.
`str_split_maxsplit_array{,_fail}` (a conditional-literal receiver that stays an array, `maxsplit` given) are new.

Mutation check: forcing either test false makes both new tests report a function-call type mismatch (array passed for
pointer); the separator mutation also breaks `github_5110_symbolic_split_fail`. No existing test reached the receiver arm.
Not run: SV-COMP, other solvers, the full suite, GOTO output diff against a base binary.

## 147. The Python extend string-length arm reads the migrated type (2026-12-10)

`python_list::build_extend_list_call` migrated `other_list.type()` to `other_type` (section 145) and then tested the legacy
type again with `is_array()` to choose between the array-size and `strlen` length. The second test now uses
`is_array_type(other_type)`. The size expression is still read from the legacy array type.

Evidence, Z3: 26 of 33 `regression/python/list_extend*` tests pass under ctest; the other six (`list_extend5{,_fail}`,
`list_extend17{,_fail}`, `list_extend_str_len{,_fail}`) are `--bitwuzla` tests, and run by hand with `--z3` they give the
expected verdicts. No new test: `list_extend_str_array{,_fail}` already reach the array arm.

Mutation check: forcing the array arm false makes both `list_extend_str_array{,_fail}` report a `strlen` argument type
mismatch (got array, expected pointer) instead of a verdict. Not run: SV-COMP, other solvers, the full suite, GOTO output
diff, clang-format 23 (local is 18).

## 148. The Python symbolic-size guard reads the IREP2 type (2026-12-10)

`python_list::set_list_symbolic_size` returned early when the list expression was not a pointer, testing
`list_expr.type().is_pointer()`. It now tests `is_pointer_type(migrate_type(list_expr.type()))`. The early return and the
rest of the function are unchanged.

Evidence, Z3: unit tests 1058/1058; the seven Python regressions `github_6261_sized`, `github_9421{,_fail,_nondet,_step_zero_fail}`,
`range35` and `range36-nondet` pass.

Mutation check: inverting the guard fails `github_9421`, `github_9421_fail`, `github_9421_nondet` and `range36-nondet`.
No new test. Not run: SV-COMP, other solvers, the full suite, GOTO output diff, clang-format 23 (local is 18).

## 149. The Python str buffer-width helper reads the IREP2 type (2026-12-10)

`str_buffer_width` (`list_mutation.cpp`), which gives the fixed width of a char-array `str` for the NUL-padded size chain in
`python_list::get_list_element_info`, took a legacy `typet` and parsed the constant size string with `binary2integer`. It now
takes the migrated symbol type and reads `array_size` as a `constant_int2t`; any other size still gives 0. The ITE chain it
feeds is still built as legacy `exprt`.

Evidence, Z3: unit tests 1058/1058; `list_str_buffer_width{,_fail}` are new (a `input()` string appended to a list, then
`count`, under `--no-unwinding-assertions --unwind 3`).

Mutation check: making the helper always return 0 turns `list_str_buffer_width_fail` into a false `VERIFICATION SUCCESSFUL`
(the `strlen` fallback is cut short by the unwind bound, the `github_3560_2_fail` failure mode). None of the 35
`github_3560*`, `list_in*`, `list_contains*`, `tuple_*`, `github_5571*` and `github_10376*` tests noticed it, which is why the
pair was added. Not run: SV-COMP, other solvers, the full suite, GOTO output diff against a base binary, clang-format 23
(local is 18; the touched hunks were formatted by hand).

## 150. The Python list index signedness tests read the IREP2 type (2026-12-11)

`python_list::build_list_at_call` (negative-index normalisation guard) and `handle_subscript_assign_none` (size-call guard)
tested `index.type().is_unsignedbv()` on the legacy type. Both now test `is_unsignedbv_type(migrate_type(..))`. A non-integer
index type is not unsigned under either representation, so the guards fire for exactly the same indices.

Evidence, Z3: unit tests 1058/1058; 271 of 271 Python regressions matching
`neg|index|setitem|list_assign|slice_assign|list_set`. `list_assign_none_neg_var{,_fail}` are new (`m[i] = None` with
`i: int = -1`, then reading the other elements and the length).

Mutation check: inverting the `build_list_at_call` test fails seven existing tests (`github_7296-negative-index`,
`list-neg-index-after-append`, `list-neg-index-after-insert`, `typed_list_index_error`, ...). Inverting the
`handle_subscript_assign_none` test fails no existing test; it fails `list_assign_none_neg_var`. Not run: SV-COMP, other
solvers, the full suite, GOTO output diff, clang-format 23 (local is 18).

## 151. The Python single-character string-method dispatch reads the IREP2 type (2026-12-11)

Seven guards in `string_method_handler.cpp` choose the single-character routine when the receiver is an integer-typed
expression: `isspace` dispatch, `handle_string_isdigit`, `handle_string_isascii`, `handle_string_isalpha`,
`handle_string_islower`, `handle_string_lower` and `handle_string_upper`. Each tested
`type().is_unsignedbv() || type().is_signedbv()` on the legacy type. All now test `is_bv_type(migrate_type(..))`, which is
the same two type ids; any other receiver type still takes the string routine.

Evidence, Z3: unit tests 1058/1058; 125 of 125 Python regressions matching
`isdigit|isalpha|isascii|islower|lower|upper|isspace|str_is|str_char|string_|str_method|python_str`.

The verdict does not distinguish the two routines on a one-character string, so `str_char_receiver_bv_dispatch` pins the
dispatch through `--goto-functions-only`: one regex per site (`__python_char_isalpha`, `_isdigit`, `_islower`, `_upper`,
`_lower`, `isspace` calls on `(signed int)c` and the `(unsigned char)c < 128` test). `str_char_receiver_bv{,_fail}` check
the verdicts of the same loop (`for c in "aB1 "`).

Mutation check: negating each of the seven guards in turn fails `str_char_receiver_bv_dispatch` and no other test of the
three; the verdict tests still pass because the string routine gives the same answer for a one-character string. Not run:
SV-COMP, other solvers, the full suite, GOTO output diff against a base binary, clang-format 23 (local is 18; the two
unrelated hunks it reformatted were reverted).
## 152. The Python symbolic-fill size signedness test reads the IREP2 type (2026-12-11)

`python_list::build_symbolic_fill_list` (`list_construction.cpp`), reached from `np.zeros`/`np.ones`/`np.full` with a
symbolic size, tested `size.type().is_unsignedbv()` twice: to emit the negative-dimensions `ValueError` guard and to skip the
cast to `size_type()`. Both now use one `size_is_unsigned = is_unsignedbv_type(migrate_type(size.type()))`. A non-integer size
type is not unsigned under either representation, so the guard and the cast apply to the same sizes.

Evidence, Z3: `symbolic_shape_zeros_signed_guard{,_fail}` are new (`nondet_int()` size assumed in `[1,3]`, and in `[-2,3]`).

Mutation check: forcing `size_is_unsigned = true` removes the guard; `symbolic_shape_zeros_signed_guard_fail` then reports
VERIFICATION UNKNOWN instead of the `ValueError` failure. Not run: SV-COMP, other solvers, GOTO output diff, clang-format 23.

## 153. The Python dunder `Any`-parameter argument test reads the IREP2 type (2026-12-11)

`dunder_other_arg` (`converter_dunder.cpp`) passes an integer operand by value to an unannotated (`Any`) method parameter,
as in `A() + 5` against `def __add__(self, other)`. The operand test was `type().is_signedbv() || type().is_unsignedbv()`; it
is now `is_bv_type(migrate_type(..))`, the same two type ids. Any other operand still goes by reference.

Evidence, Z3: `dunder_any_param_int_arg{,_fail}` check the verdicts; `dunder_any_param_int_arg_dispatch` pins the call
`b=__add__(a, (void *)5)` through `--goto-functions-only`.

Mutation check: negating the guard turns the call into `(void *)(&5)`; the dispatch test fails and the two verdict tests
still pass. Not run: SV-COMP, other solvers, the full regression suite, clang-format 23 (local is 18).

Surveyed and left alone: the three single-character arms of `compare_constants_internal` (`converter_compare.cpp`). No
Python source reached them in the 250 comparison-related tests and the single-character-literal tests probed, so a
migration there could not be mutation-checked.

## 154. The Python item-dunder `Any`-parameter argument test reads the IREP2 type (2026-12-11)

`item_dunder_arg` (`converter_dunder.cpp`) passes an integer subscript to an unannotated (`Any`) `__getitem__` or
`__setitem__` parameter by value. The test was `type().is_signedbv() || type().is_unsignedbv()`; it is now
`is_bv_type(migrate_type(..))`, the same two type ids. It is reached only when the receiver's class is not named by the
AST, as in `boxes[0][3]` with `boxes` a list of instances.

Evidence, Z3: `dunder_getitem_any_param{,_fail}` check the verdicts; `dunder_getitem_any_param_dispatch` pins the call
`x=__getitem__(.., (void *)3)` through `--goto-functions-only`. The 110 python tests that mention `__getitem__` or
`__setitem__` pass.

Mutation check: negating the guard makes the dispatch throw "subscripting an instance of class 'A' is not supported
here", so all three new tests fail. Not run: SV-COMP, other solvers, the full python label (it ran out of memory here),
clang-format 23 (local is 18).

## 155. The Python symbolic padding-width guard reads the IREP2 type (2026-12-11)

`guard_symbolic_padding_width` (`string_method_handler.cpp`), reached from `ljust`, `rjust`, `center` and `zfill` with a
non-constant width, tested `type().is_signedbv() || type().is_unsignedbv()` to choose between the `width <= len` assertion
and an unconditional refusal. It is now `is_bv_type(migrate_type(..))`, the same two type ids.

Evidence, Z3: `padding_width_bv_guard` (width in `[0,2]` verifies), `padding_width_bv_guard_fail` (width that may need
padding is refused) and `padding_width_bv_guard_dispatch` (pins `ASSERT n <= 2` through `--goto-functions-only`). The 32
string-padding and `github_10495` tests pass.

Mutation check: negating the test fails the dispatch test, `padding_width_bv_guard` and six `github_10495` tests; the `_fail`
test still passes, since the refusal is an assertion failure either way. Not run: SV-COMP, other solvers, the full python
label, clang-format 23 (local is 18).

## 156. The Python tuple-repeat count test reads the IREP2 type (2026-12-12)

`handle_tuple_operations` (`converter_binop.cpp`), for `tuple * n`, tested `count.type().is_signedbv() ||
count.type().is_unsignedbv()` and passed `count.type().is_signedbv()` to `binary2integer`. Both now read
`migrate_type(count.type())` through `is_bv_type` and `is_signedbv_type`: the same type ids.

Evidence, Z3: `tuple_repeat_const` (`(1, 2) * 2` has length 4 and the right members), `tuple_repeat_const_fail` (a wrong
member fails) and `tuple_repeat_zero` (`* 0` is empty). The 67 tuple, `github_8377` and `github_10505` tests pass.

Mutation check: forcing the guard to return nil fails all three new tests. `(1, 2) * -1` is not constant here (unary
minus), takes the existing non-constant path and is unchanged. Not run: SV-COMP, Bitwuzla, the full python label, unit
tests, clang-format 23 (local is 18).
## 157. The NumPy array element-store integer tests read the IREP2 type (2026-12-12)

`raise_if_weak_store_outside` and `fit_numpy_integer_store` (`converter_stmt.cpp`) tested
`type().is_signedbv() || type().is_unsignedbv()` on the stored value and on the array element type. Both are now
`is_bv_type(migrate_type(..))`, the same two type ids.

Evidence, Z3: `numpy_store_weak_int_fits` (127 into int8), `numpy_store_weak_int_overflow_fail` (300 into int8 raises
`OverflowError`) and `numpy_store_float_to_int_trunc` (2.7 stored into an int array reads back 2). The 89 numpy
`advanced_dtype*`, `float_store*` and new tests pass.

Mutation check: negating the value test makes the overflow test report SUCCESSFUL; negating the element test breaks the
float-store test. `numpy_store_weak_int_fits` is a boundary case and passes under both. Not run: SV-COMP, Bitwuzla (not
built here), the full numpy label (the 10-minute cap), clang-format 23 (local is 18).

## 158. The NumPy scalar-crossing width test reads the IREP2 type (2026-12-11)

`python_converter::reject_numpy_scalar_crossing` (`converter_numpy_dtype.cpp`) exempts a signed 64-bit element, which has
the model of a Python integer. The test was `type.is_signedbv() && to_signedbv_type(type).get_width() == 64`; it is now
`is_signedbv_type(type2) && type2->get_width() == 64` on `migrate_type(type)`, the same type id and width.

Evidence, Z3: `numpy_scalar_crossing_{int32,uint64}_str_fail` pin the `TypeError` for a narrow signed and a 64-bit
unsigned element (`str(a[0])`). The 89 `advanced_dtype*` and new tests pass.

Mutation check: negating the exemption fails the `uint64` test; dropping the width comparison fails the `int32` test.
`int64` is not rejected under either mutation, so no `int64` test was added. Not run: SV-COMP, other solvers, the full
suite, clang-format 23 (local is 18).

Surveyed and left alone: the bv guards in `converter_funcall.cpp` (`resolve_function_call`,
`get_function_constant_return`). No probe program and none of 600 sampled Python regressions reached them, so a migration
there could not be mutation-checked.

## 159. The Python string-repeat operand selection reads the IREP2 type (2026-12-12)

`handle_string_repetition` (`string_builder.cpp`) chose the count operand of `str * n` and `n * str` with
`type().is_signedbv() || type().is_bool()` on the right and then the left operand. Both now read
`migrate_type(..)` through `is_signedbv_type` and `is_bool_type`: the same type ids. The `make_repeat_call` cast test
(`is_signedbv() || is_unsignedbv()`) is unchanged: the call argument is converted to the parameter type anyway, so no
test can pin it.

Evidence, Z3: `str_repeat_int_count` (`"ab" * n`), `str_repeat_lhs_count` (`n * "ab"`), `str_repeat_bool_count`
(`"ab" * True`) verify and `str_repeat_int_count_fail` (wrong expected value) fails.

Mutation check: negating the right-operand test makes the first three tests and `string-repeat-fresh-target` report
`Unsupported string repetition type` or a typecast error; negating the left-operand test fails `str_repeat_lhs_count`.
Not run: SV-COMP, Bitwuzla, unit tests, the full python label, clang-format 23 (local is 18).

## 160. The Python unary bool-promotion test reads the IREP2 type (2026-12-12)

`python_converter::get_unary_operator_expr` (`converter_unop.cpp`) promotes a bool operand to int for every unary
operator but `not`, with `unary_sub.type().is_bool()`. It now reads `is_bool_type(migrate_type(unary_sub.type()))`: the
same type id.

Evidence, Z3: `github_7551_unary_on_bool` (`-True`, `~True`, `-x`, `~b`, `-(1 == 1)`) and
`github_7551_unary_on_bool_fail` pass; the 23 unary and `not` tests pass.

Mutation check: negating the test fails both `github_7551` tests. Not migrated: the `!value.type().is_bool() &&
str_truth.type().is_bool()` guard in the `not <str>` path of the same file. Negating either operand leaves every
`unary_not_string*`, `github_9661*`, `list_not_truthiness*` and `dict_condition_truthiness*` test passing (for a bool
`value` the branch returns the same `not` as the fall-through), so no test can pin it. Not run: SV-COMP, Bitwuzla (not
built here), the full python label, clang-format 23 (local is 18).
## 161. The Python `math.comb` argument type guard reads the IREP2 type (2026-12-12)

`handle_math_comb` (`builtins.cpp`) rejected a non-integer `n` or `k` with
`!type().is_signedbv() && !type().is_unsignedbv()`. Both guards now read `migrate_type(..)` through `is_signedbv_type` and
`is_unsignedbv_type`: the same type ids.

Evidence, Z3: `comb_int_args` (`math.comb(n, k)` with variables) verifies, `comb_int_args_fail` (wrong expected value) fails,
and `combo1`, `combo2`, `combo3`, `combo4`, `math2`, `math_edge_comb_{fail,success}`, `harness_math_comb` pass.

Mutation check: inverting both guards makes `comb_int_args`, `combo1`, `combo3` and `math2` report an uncaught `TypeError`.
The rejection arm cannot be pinned by itself: with both guards inverted, `math.comb(5.5, 2)` and `math.comb(5, 2.5)` still end in
`TypeError` through a later path, so no test written for that arm failed under the mutation, and none was added.
Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 162. The Python `complex_handler::normalize_numeric_expr` int/bool test is not migrated (2026-12-12)

`normalize_numeric_expr` (`complex_handler.cpp`), reached from `complex(x, y)` in `builtins.cpp`, promotes an int or bool
operand to double with `type().is_signedbv() || type().is_unsignedbv() || type().is_bool()`. The test maps to
`is_bv_type(..) || is_bool_type(..)` on `migrate_type(..)`, the same type ids.

Not migrated: no test can pin it. With the test negated, `complex(n, b)` and `complex(n)` over a non-constant `int` and
`bool` (the new probes), and the existing `complex_attr_int_promotion`, still give the same verdicts, because the operand is
converted to double again further down. A change that no test can distinguish from its negation is not taken. Same site
class as the `not <str>` guard in §160.

Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 163. The Python constant char-comparison folder reads the IREP2 type (2026-12-12)

`python_converter::compare_constants_internal` (`converter_compare.cpp`) folds a comparison of constant chars and
strings. Its four int-typed operand tests (`is_unsignedbv() || is_signedbv()`) now share one lambda reading
`is_unsignedbv_type(migrate_type(..)) || is_signedbv_type(migrate_type(..))`: the same type ids.

Evidence, Z3: unit tests 1058/1058; 65 of the 66 python tests matching `compar|ordered|string-comparison` pass (the 66th
did not finish inside the 9-minute cap).

Mutation check: negating the lambda fails `str_ordered_compare`, `string-comparison` and `class_object_ordered_compare_fail`,
so no test was added. Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 164. The Python inexact number-join check reads the IREP2 type (2026-12-12)

`python_converter::reject_inexact_number_join` (`converter_expr.cpp`) refuses a read of a name that holds an int on one
path and a float on another when the int is not stored exactly (#8418). Its two type tests (`is_floatbv()`,
`is_signedbv()`) now read `is_floatbv_type(migrate_type(..))` and `is_signedbv_type(..)` of one migrated type: the same
type ids.

No existing test reached the refusal with a `signedbv` read. New `github_8418_loop_inexact_int_join_unsupported` pins it
(a `while` loop reading `x` before the block that rebinds it to a float).

Evidence, Z3: unit tests 1058/1058; python tests matching `path_dependent|number_join|8407|8971|8408|8417|11093|9936|8418`
pass. Mutation check: negating the predicate fails the new test and no other. Not run: SV-COMP, Bitwuzla, the full
python label.
## 165. Two Python `str_conv.cpp` int-type tests are not migrated (2026-12-12)

`function_call_expr::handle_int_to_bytes` widens the source value with `!value.type().is_unsignedbv()` and picks the width
with `is_signedbv() || is_unsignedbv()`. `extract_string_from_symbol` decodes a single constant char with
`val.is_constant() && val.type().is_signedbv()`. Each maps to `is_unsignedbv_type`/`is_signedbv_type` on
`migrate_type(..)`, the same type ids.

Not migrated: no test can pin either one. With the `int.to_bytes` guard negated and the width selection negated, the eight
tests matching `int_to_bytes*` and `python_irep2_adjust_only_to_bytes*` still pass. With the `extract_string_from_symbol`
test negated, the eight `complex_str*` tests still pass, as does `complex(s)` over a single-char `s = "7"` (the
`complex()` string path in `builtins.cpp`, the only caller outside `str_conv.cpp` that passes a symbol of that shape). A
change that no test can distinguish from its negation is not taken. Same site class as §160 and §162.

Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 166. The Python `divmod` bool-operand widening reads the IREP2 type (2026-12-13)

`python_math::handle_divmod` (`python_math.cpp`) widens a bool dividend or divisor to an int (`divmod(7, True) == (7, 0)`).
Its two tests (`dividend.type().is_bool()`, `divisor.type().is_bool()`) now read `is_bool_type(migrate_type(..))`: the same
type id.

The divisor test was already pinned by the `github_10243_bool_divisor*` tests. New `divmod_bool_dividend` (`divmod(True, 2)
== (0, 1)`) and `divmod_bool_operands_fail` pin the dividend test.

Evidence, Z3: unit tests 1058/1058; 27 python tests matching `divmod|github_10243` pass. Mutation check: negating the
dividend predicate fails both new tests and three existing ones (`divmod_float`, `divmod_negative_float`,
`github_10243_bool_divisor`). Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 167. The Python `--function` harness scalar-pointee test reads the IREP2 type (2026-12-13)

`python_converter` builds the `--function` harness argument for a bytes or list parameter, which decays to a pointer to a
scalar element, as a nondet-length static array. The test for that shape (`is_pointer()` with a `signedbv`, `unsignedbv`,
`bool` or `floatbv` subtype) now reads `is_pointer_type(..)` and `is_bv_type`/`is_bool_type`/`is_floatbv_type` of the
pointee of one `migrate_type(..)`: the same type ids.

Evidence, Z3: unit tests 1058/1058; the 10 python tests matching `bytes_param_harness|harness_bytes_param|function-option|
github_5658` pass. Mutation check: negating the pointee test fails `bytes_param_harness_backing`, `github_5658` and
`harness_bytes_param_len_bound`, so no test was added. Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23
(local is 18).
## 168. The bounded-math `literal_double` type tests read the IREP2 type; `constant_value` is not migrated (2026-12-13)

`literal_double` (`bounded_math.cpp`), reached from `math.pow` and the other bounded `math.*`/`numpy.*` calls, reads a
number literal with `is_floatbv()` and `is_signedbv() || is_unsignedbv()`. Both now read `is_floatbv_type`,
`is_signedbv_type` and `is_unsignedbv_type` of one `migrate_type(..)`: the same type ids.

Mutation check: negating both the float and the integer arm fails `math_pow_exact_runtime_edge`, `math_pow_no_fold_success`,
`math_pow_runtime_success` and `math_pow_special_edge`, so no test was added.

Not migrated: the same two tests in `constant_value` (the `math.hypot` n-ary fold). With both arms negated, a new test over
`math.hypot` of int, float and mixed literals (with its `_fail` twin) still gave the same verdicts, so no test can pin it, and
the test pair was dropped. Same site class as §160 and §162.

Evidence, Z3: unit tests 1058/1058; `math_pow_exact_runtime_edge`, `math_pow_no_fold_success`, `math_pow_runtime_success`,
`math_pow_special_edge` and `math_pow_cube_fail` pass. `math_pow_domain_fail` did not finish inside 300 s, with or without
this change (`origin/master` build), so it is not evidence either way.

Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 169. The Python list-literal int/float classification reads the IREP2 type (2026-12-13)

`python_list::get` (`list_construction.cpp`) classifies each element of a list literal as float, int-like or other, then
promotes the int-like elements to double in a mixed int/float literal. Both classifications (`is_floatbv()`,
`is_signedbv() || is_unsignedbv() || is_bool()`) now read `is_floatbv_type`, `is_bv_type` and `is_bool_type` of one
`migrate_type(..)`: the same type ids.

Evidence, Z3: 53 python tests matching list/float/promotion/mixed names pass. Mutation check: negating the float test and
the promotion test fails `list_int_float_promotion`, so no test was added. Not run: SV-COMP, Bitwuzla, the full python
label, clang-format 23 (local is 18).

## 170. The Python dict-value scalar tests read the IREP2 type (2026-12-13)

`dict_get_optional_type` (`converter_class.cpp`) and `param_list_dict_value_type` (`converter_expr.cpp`) accept a dict
value annotation only when it is an int, float or bool. Both tests (`is_signedbv()`, `is_floatbv()`, `is_bool()`) now
read `is_signedbv_type`, `is_floatbv_type` and `is_bool_type` of one `migrate_type(..)`: the same type ids. Unsigned
stays excluded, as before. `lacks_binary_dunder` (`converter_dunder.cpp`) was left alone: its operand type can have an
empty id, which `migrate_type` throws on where the legacy test returned false.

Evidence, Z3: unit tests 1058/1058; 161 python tests matching dict/optional names pass. Mutation check: negating the
signed-int test in each function fails `github_10831_dict_get_attr` and `dict_value_from_list_param_annotated`, so no
test was added. Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18).

## 171. The Python scalar-subscript rejection reads the IREP2 type (2026-12-13)

`python_converter::reject_scalar_subscript` (`converter_expr.cpp`) raises `TypeError: '<int|float|bool>' object is not
subscriptable` for a subscripted scalar. The scalar test and the choice of name (`is_signedbv()`, `is_unsignedbv()`,
`is_floatbv()`, `is_bool()`) now read `is_bv_type`, `is_floatbv_type` and `is_bool_type` of one `migrate_type(..)`: the
same type ids. The array/pointer/struct early return stays on the legacy type, so `migrate_type` runs only on the
remaining types.

Evidence, Z3: unit tests 1058/1058; the 10 python tests whose `test.desc` names "not subscriptable" pass; 123 further
python tests matching subscript/index/tuple/list/numpy names passed before the 9-minute cap cut the run (no failure
seen). Mutation check: inverting the integer test fails `github_4665_fail`, so no test was added. Not run: SV-COMP,
Bitwuzla, the full python label, clang-format 23 (local is 18; the touched lines are clean under 18).

## 172. The Python dict pop/popitem scalar tests read the IREP2 type (2026-12-13)

`retrieve_list_value` (`dict_methods.cpp`), shared by `handle_dict_pop` and `handle_dict_popitem`, picks how to read a
`PyObj` value from the result type: float, int (signed or unsigned), then bool. The three tests now read `is_floatbv_type`,
`is_signedbv_type`/`is_unsignedbv_type` and `is_bool_type` of one `migrate_type(..)`: the same type ids. The
`char*` test and the `result_type` chains in the two `__ESBMC_list_at` readers of the same file are unchanged.

Evidence, Z3: unit tests 1058/1058; 157 of the 159 python tests using `.pop(`/`.popitem(` pass, the other two
(`list_pop11_nondet`, `object-empty-not-found`) need Boolector, which is not built here. Mutation check: negating the
three tests fails `github_9082_pop_method` and `github_9082_class_value`, so no test was added. Not run: SV-COMP,
Bitwuzla, the full python label, clang-format 23 (local is 18).

## 173. The Python dict get/setdefault scalar tests read the IREP2 type (2026-12-13)

`handle_dict_get` and `handle_dict_setdefault` (`dict_methods.cpp`) pick how to read a `PyObj` value from the result
type: float, int (signed or unsigned), then bool. In each, the three tests now read `is_floatbv_type`,
`is_signedbv_type`/`is_unsignedbv_type` and `is_bool_type` of one `migrate_type(..)`: the same type ids. The
`handle_dict_pop` reader is section 172.

Evidence, Z3: unit tests 1058/1058; the 52 python tests matching dict/get/setdefault/optional names pass. Mutation check,
per site: inverting the three tests in `handle_dict_get` fails `github_9625_get_str{,_fail}` and `github_9625_dict_call`;
in `handle_dict_setdefault` it fails `dict_setdefault_list`, so no test was added. Not run: SV-COMP, Bitwuzla, the full
python label, clang-format 23 (local is 18).


## 174. The Python string-repeat count tests read the IREP2 type (2026-12-13)

`make_repeat_call` (`string_builder.cpp`) casts the repeat count of `str * n` to `long long` unless it is an int. The
int test and the bool test (`is_signedbv()`, `is_unsignedbv()`, `is_bool()`) now read `is_signedbv_type`,
`is_unsignedbv_type` and `is_bool_type` of one `migrate_type(..)`: the same type ids. The bool arm was already
unreachable, since it sits behind the int test.

Evidence, Z3: unit tests 1058/1058; 25 python tests (the string-repeat set and `github_9337_repeat*`,
`github_10535_repeat*`) pass. Mutation check: inverting the int test passes the same 25 tests, because casting an int
count to `long long` is a no-op, so no test can pin this site and none was added. Not run: SV-COMP, Bitwuzla, the full
python label, clang-format 23 (local is 18).

## 175. The Python dict subscript scalar tests read the IREP2 type (2026-12-13)

`handle_dict_subscript` (`dict_access.cpp`) picks how to read a `PyObj` value from the resolved value type: the
mixed int/float check, then float, int (signed or unsigned) and bool. The four tests now read `is_floatbv_type`,
`is_signedbv_type`/`is_unsignedbv_type` and `is_bool_type` of one `migrate_type(..)`: the same type ids. The resolved
type can still be nil here (no annotation to infer from), and `migrate_type` cannot take a nil type, so a nil type
migrates as the empty type, which fails every scalar test as the legacy nil did. The pointer, struct and dict tests
that follow are unchanged.

Evidence, Z3: unit tests 1058/1058; `--goto-functions-only` output is identical before and after for `dict23`,
`github_8947_nondet_dict_fn_fail` and `github_9625_dict_call`; 531 of the 533 `regression/python/*dict*` tests passed,
and the other two (`dict23`, `github_8947_nondet_dict_fn_fail`) exceeded the time cap under Z3 here on 4 cores, with the
same GOTO as before. Mutation check: negating the int, float and bool tests fails `dict1` and `dict3`, so no test was
added. Not run: SV-COMP, Bitwuzla, clang-format 23 (local is 18).

## 176. The Python list element-width scalar tests read the IREP2 type (2026-12-13)

`python_list::uniform_elem_size` and `build_shallow_copy_call` (`list_mutation.cpp`) decide whether a recorded element
type has a static byte width: signed/unsigned int, float, bool and (in `uniform_elem_size`) struct. Both already
migrated the type to measure it. The tests now read `is_signedbv_type`, `is_unsignedbv_type`, `is_floatbv_type`,
`is_bool_type` and `is_struct_type` of that one `type2tc`, which is also what `type_byte_size` receives: the same type
ids. A nil element type migrates as the empty type, which fails every test as the legacy nil did, so an unrecorded or
unmeasurable element still leaves the width at 0.

Evidence, Z3: `--goto-functions-only` output is identical before and after (timing lines aside) for
`github_10428_copies`, `github_10023_copy` and `github_10428_nondet`; 58 of 58 tests matching `github_10428`,
`github_10023`, `list_copy`, `list_concat` and `list_eq` pass. A wider `list` run was cut off by the time and memory
caps. Mutation check: dropping the float test at both sites passes the same 58 tests, so no test pins the float arm of
these sites and none was added. Not run: SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18; its
warnings are on lines this change does not touch).

## 177. The Python complex handler scalar tests read the IREP2 type (2026-12-13)

`complex_handler.cpp` decides whether an operand is a real number (float, signed or unsigned int, bool) in four places:
the operand promotion to double, `normalize_numeric_expr`, the Python type name used in `TypeError` messages, and the
`is_real_numeric` lambda of the binary-operator path. The tests now read `is_floatbv_type`, `is_signedbv_type`,
`is_unsignedbv_type` and `is_bool_type` of one migrated type: the same type ids. A nil type migrates as the empty type,
which fails every test as the legacy nil did, so an untyped operand is still not treated as numeric. The complex, array
and `type_to_string` branches are unchanged.

Evidence, Z3: unit tests 1059/1059; `--goto-functions-only` output is identical before and after (temp-dir names aside)
for `complex_nondet`, `complex_cmath_log` and `complex_cmath_log_errors`; the 7 tests matching
`complex_(add|mul|sub|div|abs|binop|mixed|real)` pass. In the 120-test `python.*complex` run, `complex_cmath_log`,
`complex_cmath_log_base` and `complex_cmath_log_errors` fail at the solver time and memory cap here (about 7 GB, no
output change in the GOTO), so they were not used as evidence. Mutation check: negating the bool test and the
`normalize_numeric_expr` int test fails `complex_binop_promotion`, so no test was added. Not run: SV-COMP, Bitwuzla, the
full python label, clang-format 23 (local is 18).

## 178. The Python list access scalar tests read the IREP2 type (2026-12-14)

`list_access.cpp` tests an element type for bool, int and float in five places: the accumulator type of a diagonal
`trace`, `prefer_float` and `record_float_slice_type` for a slice of a mixed int/float literal,
`dispatches_numeric_read`, and the float arm of `extract_pyobject_value`. The tests now read `is_bool_type`,
`is_signedbv_type`, `is_unsignedbv_type` and `is_floatbv_type` of one migrated type: the same type ids. A nil type
(an unrecorded numeric element type, for instance) migrates as the empty type, which fails every test as the legacy nil
did. The width comparison in `trace` still reads the legacy type.

Evidence, Z3: unit tests 1059/1059; 88 of the 90 `regression/python` tests matching `trace|slice` pass,
`list-slice-step-reverse` fails because this build has no Bitwuzla (the test passes `--bitwuzla`), and one slice test
hit the time cap. Mutation check: negating the bool test in `trace` and the float tests in `dispatches_numeric_read` and
`extract_pyobject_value` makes the Python operational-model conversion fail ("Element size cannot be zero"), so these
sites are reached on every Python run. Not run: SV-COMP, Bitwuzla, the full python label, `--goto-functions-only`
diff against a base binary, clang-format 23 (local is 18; the diff is clean under it).
## 179. The Python list equality scalar tests read the IREP2 type (2026-12-14)

`list_query.cpp` tests element types in four places: the numeric check of `fast_elem_equality`, the `may_hold_int`
test of the unrecorded-operand path, the numeric check of the nested-equality builder, and the int/float mix test. They
now read `is_signedbv_type`, `is_unsignedbv_type` and `is_floatbv_type` of one migrated type: the same type ids. A nil
type migrates as the empty type, which fails every scalar test as the legacy nil did. The bool and tuple tests are
unchanged.

Evidence, Z3: unit tests 1059/1059; the 18 `python/(list_eq|list.*compar|list_equal|list_mixed|list_nested_eq|list_float)`
tests pass. Mutation check: negating the first numeric test and the float test fails 5 of those 18
(`list_eq_appended_nested`, `list_eq_appended_nested_in_function`, `list_eq_bounded`, `list_eq_empty_inner` and
`list_eq_empty_inner_fail`), so no test was added. Not run: SV-COMP, Bitwuzla, the full python label (a wider
`python.*(list|eq|compar)` run was cut off by its time cap), `--goto-functions-only` diff, clang-format 23 (local is 18;
its warnings are on lines this change does not touch).

## 180. The Python list mutation scalar tests read the IREP2 type (2026-12-14)

`list_mutation.cpp` tests a value type for bool, int and float in two places: `kind_of`, which picks the store
kind of an element assignment, and the float arm of the type-id argument of `set_at`. The tests now read
`is_bool_type`, `is_signedbv_type`, `is_unsignedbv_type` and `is_floatbv_type` of one migrated type: the same type ids.
A nil type migrates as the empty type, which fails every scalar test as the legacy nil did, so `kind_of` still falls
through to the array, pointer and tuple tests. The `is_integer_type` lambda of the repeat path is unused and is left.

Evidence, Z3: unit tests 1059/1059; the 72 `python` tests matching `list.*(assign|setitem|mutat|store|repeat|append)`
passed (a wider `list` run was killed by the memory limit). `kind_of` is reached by a store that changes the slot's
type. `list_store_retype` (bool over int, int over float, float over int) passes, and negating the bool test in
`kind_of` makes it fail, which the earlier list-assignment tests did not. `list_store_retype_fail` pins the failing
verdict. Not run: SV-COMP, Bitwuzla, the full python label, `--goto-functions-only` diff against a base binary,
clang-format 23 (local is 18; the diff is clean under it).

## 181. The Python literal element scalar tests read the IREP2 type (2026-12-14)

`python_list::infer_literal_element_type` classifies each element of a list literal as float or as int/bool to decide
whether the literal is a mixed int/float list that construction promotes to doubles. The tests now read
`is_floatbv_type`, `is_signedbv_type`, `is_unsignedbv_type` and `is_bool_type` of one migrated type: the same type ids.
A nil type migrates as the empty type, which fails every test as the legacy nil did. The remaining legacy tests in
`list_construction.cpp` (range bound, constant decoding) and `list_strided_consumers.cpp` are unchanged.

Evidence, Z3: unit tests 1059/1059; the 194 `python` tests matching
`list_literal|github_6640|github_3788|github_29|builtin_all|github_10393|github_10461` pass. Mutation check: negating
the float test, and negating the int/bool test, each make `list_literal_mixed_index` fail (the existing tests did not
catch either); the unmutated build passes it. `list_literal_mixed_index_fail` pins the failing verdict. Not run:
SV-COMP, Bitwuzla, the full python label, `--goto-functions-only` diff against a base binary, clang-format 23 (local is
18).

## 182. The symbolic numpy view sum type reads the IREP2 type (2026-12-14)

`python_list::try_reduce_symbolic_view` picks the accumulator type of `sum`/`mean` over a symbolic-shape view: the
element type if it is a float, else `ll_type()`. The test now reads `is_floatbv_type` of the migrated element type; a
nil type migrates as the empty type and fails it as before. Other legacy tests in `list_strided_consumers.cpp` and the
range-bound and constant-decoding tests in `list_construction.cpp` are unchanged.

Evidence, Z3: unit tests 1059/1059; 199 `numpy` tests matching `nd_view|reducer|sum` pass. Mutation check: negating the
float test makes `nd_view_symbolic_float_sum_success` fail (the existing integer-only reducer tests did not catch it);
the unmutated build passes it. `nd_view_symbolic_float_sum_fail` pins the failing verdict. Not run: SV-COMP, Bitwuzla,
the full numpy label, `--goto-functions-only` diff against a base binary, clang-format 23 (local is 18). `mean` over a
float view compared with `10.25 / 3` fails under `--incremental-bmc` on this build; it is independent of this change and
is not pinned.

## 183. The symbolic range bound type test reads the IREP2 type (2026-12-14)

`python_list::handle_symbolic_range` falls back to the empty list when the stop bound has no integer type (the
unresolved return type of `github_4525`). The test now reads `is_signedbv_type` and `is_unsignedbv_type` of the migrated
bound type: the same type ids. A nil type migrates as the empty type and fails both, as the legacy nil did, so the
fallback is still taken. The bool test of `build_element_replacement` in `list_mutation.cpp` is left on the legacy type:
no test distinguishes it (`xs[0] = True` over float and parameter lists fail identically before and after).

Evidence, Z3 only (no Bitwuzla build here): unit tests 1060/1060; the 10 `python` tests matching
`range36-nondet|typed_list_gate_range|github_4525` pass; `--goto-functions-only` output for `github_4525_wrapper` differs
from the base binary only in timings. Mutation check: inverting the test fails `range36-nondet` and
`typed_list_gate_range_float_fail`, so no test was added. Not run: SV-COMP, Bitwuzla, the full python label,
clang-format 23 (local is 18; the diff is clean under it).

## 184. The range constant decoding reads the IREP2 type (2026-12-14)

`python_list::build_list_from_range` decodes a constant bound, or the operand of a unary minus, with
`binary2integer(value, is_signed)`. The flag now reads `is_signedbv_type` of the migrated type: the same type ids. A nil
type migrates as the empty type and decodes as unsigned, as the legacy nil did.

The flag is not observable here. The result goes through `to_int64()`, and a 64-bit negative value decoded as unsigned
wraps back to the same `int64`. Inverting both flags leaves `list(range(-3, 3))` verifying, so no test was added: the
mutation check could not be met, and this step is a type-source change only.

Evidence, Z3 only (no Bitwuzla build here): unit tests 1060/1060; the 100 `python` tests matching `range` pass. Not run:
SV-COMP, Bitwuzla, the full python label, clang-format 23 (local is 18; the diff is clean under it).

## 185. The Python dict scalar tests read the IREP2 type (2026-12-15)

`python_dict_handler::resolve_dict_subscript_types` decides whether a comparison operand is a primitive (signed or
unsigned integer, bool, float) before it retypes a dict read, and `recorded_value_type` leaves a float out. Both tests
now read the type ids of the migrated type. A nil type migrates as the empty type and fails every test, as the legacy
nil did.

Evidence, Z3 only: unit tests 1060/1060; the 278 `regression/python/dict*` tests pass, except `dict23` (THOROUGH, over
150 s on the base binary too) and `dict_splat_symbolic_key_mixed` (76 s, passes). Mutation check on the primitive test:
inverting it fails 19 existing tests (`dict3`, `dict4`, `dictcomp`, `dict_union`, ...), so no test was added. The float
test in `recorded_value_type` was not mutation-checked. Not run: SV-COMP, Bitwuzla, the full python label,
`--goto-functions-only` diff, clang-format 23 (local is 18).

## 186. The remaining Python dict scalar tests read the IREP2 type (2026-12-15)

`scalar_kind` in `dict_access.cpp` (str or number classification of a dict's value type) and the all-float test of
`create_dict_from_literal` in `dict_construction.cpp` now read the type ids of the migrated type. The nil-safe
`scalar_probe_type` moves from `dict_type_resolution.cpp` to `python_dict_internal.h` so the three dict files share it.
A nil type migrates as the empty type and fails every test, as the legacy nil did. A `get_typet` throw in the all-float
loop is still caught and declines the float path.

Evidence, Z3 only: unit tests 1060/1060; the 281 `regression/python/dict*` tests pass, except `dict23` and
`dict_splat_symbolic_key_mixed` (not run, slow). Mutation checks: inverting the `scalar_kind` number test fails 18 dict
tests (`dict3`, `dict4`, `dict14`, ...). The all-float test was not mutation-checked: inverting it changes no test that
runs under Z3 (`github_3719_4-nondet` needs Boolector, which this build lacks). Not run: SV-COMP, Bitwuzla, the full
python label, `--goto-functions-only` diff, clang-format 23 (local is 18; touched lines are clean).

## 187. The string repetition count bool test reads the IREP2 type (2026-12-15)

`string_builder::handle_string_repetition` folds `"s" * True` and `"s" * x` for a constant bool `x` through the
`get_repeat_count` lambda. Its two bool tests, on the count operand and on the value of a symbol it names, now read
`is_bool_type` of `python_expr::scalar_probe_type`: the same type id. A nil type migrates as the empty type and fails
the test, as the legacy nil did, so the lambda still falls through to the integer path.

Evidence, Z3 only: unit tests 1063/1063; 215 `python` tests matching `string|str_|github_3140|github_10535` pass, none
fail (the run was cut at 540 s after 215 of 560, so the rest were not run). Mutation check: inverting the operand test
fails `string-repetition`, `string-repetition-edge`, `string-repeat-fresh-target` and `github_10535_repeat_fail`, so no
test was added. The symbol-value test was not mutation-checked. Not run: SV-COMP, Bitwuzla, the full python label,
`--goto-functions-only` diff, clang-format 23 (local is 18; the diff is clean under it).

## 188. The Python dunder scalar tests read the IREP2 type (2026-12-15)

`python_converter::retype_placeholder_to_class` (the placeholder-type test on the existing symbol type) and
`python_converter::lacks_binary_dunder` (the scalar-operand test) in `converter_dunder.cpp` now read the type ids of
`python_expr::scalar_probe_type`: signed, unsigned, float and bool. Same type ids; a nil type migrates as the empty type
and fails every test, as the legacy nil did. The `none_type()` and pointer-to-empty tests are unchanged.

Evidence, Z3 only (this build has no Bitwuzla): unit tests 1063/1063; the 565 `regression/python` tests matching
`dunder|class|operator|add|ops|inherit` ran, 559 pass and the 6 failures need Bitwuzla or cvc5, which are not built.
Mutation check: inverting the operand test in `lacks_binary_dunder` fails `binop_missing_dunder`,
`binop_missing_dunder_fail` and `binop_missing_rdunder_fail`, so no test was added; the restored build passes all 40
`dunder` tests. The `retype_placeholder_to_class` test was not mutation-checked. Not run: SV-COMP, Bitwuzla, the full
python label, `--goto-functions-only` diff, clang-format 23 (local is 18; the touched lines are clean).

## 189. The Python str_conv scalar tests read the IREP2 type (2026-12-15)

`function_call_expr::handle_int_to_bytes` (the unsigned test and the signed/unsigned width test on the value) and
`function_call_expr::extract_string_from_symbol` (the signed constant test) in `str_conv.cpp` now read the type ids of
`python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and fails every test, as the
legacy nil did.

Evidence, Z3 only (this build has no Bitwuzla): unit tests 1063/1063; 98 `regression/python` tests matching
`to_bytes|bytes|decode|bytearray|int_to` and 24 matching the int/float-from-string and `to_bytes` names pass. Mutation
check not met, so no test was added: inverting the unsigned test, forcing the width fallback, and negating the signed
constant test each leave all those tests green. The first two are equivalent mutants (a cast to the same unsigned type
is a no-op, and Python ints are 64-bit either way); the signed constant arm was not reached by any test tried. Not run:
SV-COMP, Bitwuzla, the full python label, `--goto-functions-only` diff, clang-format 23 (local is 18; touched lines are
clean).

## 190. The bounded math constant decoding reads the IREP2 type (2026-12-15)

`constant_value` in `bounded_math.cpp`, which decodes a literal argument of `math.hypot`, now reads the type ids of
`python_expr::scalar_probe_type` for its float and int tests. Same type ids; a nil type migrates as the empty type and
fails both tests, as the legacy nil did, so the argument is treated as non-constant and takes the runtime path.

Evidence, Z3 only (this build has no Bitwuzla): unit tests 1063/1063; the six `math_edge_hypot`, `math_import6`,
`math34_geom` and `harness_cmath_abs_fail` tests give their expected verdicts when run directly with `--z3`. Mutation
check not met, so no test was added: negating the float test leaves all of them green. Not run: SV-COMP, Bitwuzla,
the full python label, ctest on the python label (it timed out in this container), `--goto-functions-only` diff,
clang-format 23 (local is 18; touched lines are clean).

## 191. The numpy.random scalar tests read the IREP2 type (2026-12-15)

`numpy_random::materialize_population` (the literal-population element test) and `numpy_random::evaluate_once` (the
integer and real-number argument tests) now read the type ids of `python_expr::scalar_probe_type`: signed, unsigned,
float and bool. Same type ids; a nil type migrates as the empty type and fails every test, as the legacy nil did, so the
argument is still refused with the same `TypeError`.

Evidence, Z3 only (this build has no Bitwuzla): unit tests 1063/1063; the 164 `numpy` label tests matching
`rand|choice|sample|perm|shuffle` and the 42 `regression/python` random tests pass. Two tests added:
`random_uniform_str_bound_fail` and `random_choice_str_call_population_fail` pin the two refusals. Mutation check: with
the real-number test no longer rejecting a `str`, the first reaches the solver and ends in `Unexpected type in typecast
to fpbv`; with the population test no longer rejecting a `str`, the second fails. Not run: SV-COMP, Bitwuzla, the full
numpy label, `--goto-functions-only` diff, clang-format 23 (local is 18; touched lines are clean).

## 192. The Python unary and truthiness scalar tests read the IREP2 type (2026-12-15)

`unary_numeric_type` (float operand of unary `+`/`-`) and `python_converter::build_emptiness_check` (the two bool tests
that decide whether a string truth value is negated) in `converter_unop.cpp` now read `is_floatbv_type` and
`is_bool_type` of `python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and fails every
test, as the legacy nil did.

Evidence, Z3 only (this build has no Bitwuzla or cvc5): unit tests 1063/1063; the 310 `regression/python` tests matching
`unary|usub|neg|truth|invert|not` pass, and `object-empty-not-found` fails because it pins `--bitwuzla`. Mutation checks:
inverting the float test fails `unary_call_operand`; inverting the first bool test fails `github_8713_str_literal_truth`,
`github_8713_str_literal_truth_fail` and `dict_empty_store_expr`, so no test was added. `complex_pow_float_exponent`
(THOROUGH, `--fp2bv`) was killed by the container's memory limit under Z3 and is not a result. Not run: SV-COMP,
Bitwuzla, the full python label, `--goto-functions-only` diff, clang-format 23 (local is 18; the diff is clean under it).

## 193. The Python tuple-arithmetic and boolean-operand type tests read the IREP2 type (2026-12-16)

`python_converter::tuple_binop_type` (the signed/float operand tests and the float result test) and
`python_converter::extract_type_from_boolean_op` (the bool operand test) in `converter_types.cpp` now read the type ids
of `python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and fails every test, as the
legacy nil did, so a tuple slot with a non-numeric operand still stays Any.

Evidence, Z3 only (this build has no Bitwuzla): unit tests 1063/1063; the 363 `regression/python` tests matching
`attr_tuple|github_8918|tuple|bool_op|and_or|logical` pass. Mutation checks: inverting the number test makes
`attr_tuple_arith_elements` run past a 60 s limit (the slot falls back to the pointer path); inverting the bool test
fails `github_10130_str_param_boolop_refused`, `github_9447_str_boolop`, `github_9447_str_boolop_fail` and
`optional_int_truthy_eq`, so no test was added. Not run: SV-COMP, Bitwuzla, the full python label,
## 194. The lambda narrowing and list bool-slot tests read the IREP2 type (2026-12-16)

`python_lambda::narrowed_parameter_types` (a signed-int argument passed to a float parameter) and
`python_list::build_element_replacement` (the bool test that keeps a bool slot typed as a bool) now read
`is_signedbv_type`, `is_floatbv_type` and `is_bool_type` of `python_expr::scalar_probe_type`. Same type ids; a nil type
migrates as the empty type and fails every test, as the legacy nil did.

Evidence, Z3 only (this build has no Bitwuzla or cvc5): unit tests 1063/1063; the 241 `regression/python` tests matching
`lambda|list_set|list_assign|setitem|bool` pass. Mutation checks: negating the signed-int test and the bool test fails 13
of them (`github_10668_lambda_*`, `github_10671_lambda_*`, `github_10672_lambda_split*`, `github_10558_lambda_*`,
`github_10542_bool_slot{,_fail}`), so no test was added. Not run: SV-COMP, Bitwuzla, the full python label,
`--goto-functions-only` diff, clang-format 23 (local is 18; the diff is clean under it).

## 195. The dynamic-type literal and operand scalar tests read the IREP2 type (2026-12-16)

`dynamic_type_handler` build_add_literal, build_sub_literal, build_div_literal and unmodelled_str_operand tested
bool, signed and unsigned on the legacy type. They now share one file-local `is_int_or_bool_type` over
`python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and fails the test, so a literal
of an unsupported type is still refused with the same error.

Evidence, Z3 only: the 110 `regression/python` tests matching `github_8472|github_8887|github_8971|dynamic_type.*unsupported`
pass. Mutation check: negating the helper fails `github_8472_rpn_eval_unsupported` and
`dynamic_type_scalar_tag_augassign_num_fail`, so no test was added. Unit tests 1063/1063. Not run: SV-COMP, Bitwuzla, the full
python label, `--goto-functions-only` diff, clang-format 23 (local is 18; the touched hunks are clean under it).

## 196. The tagged-scalar literal match and the replace() count check read the IREP2 type (2026-12-16)

`type_handler::tagged_scalar_type_matches` and `symbolic_replace_count` tested bool, signed and unsigned on the legacy
type. They now probe `python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and fails the
test, so an unsupported literal or count type still takes the same branch and the same error. `get_python_type_name` and
`is_numeric_scalar_type` stay legacy: they receive arbitrary types, and `migrate_type` throws on an unexpected one.

Evidence, Z3 only: unit tests 1063/1063; `github_10028_replace_count`, `github_8372_replace`,
`dynamic_type_scalar_tag_augassign_num{,_fail}` and the first 80 `dynamic_type*` tests pass; new
`replace_count_float_unsupported_fail` pins the refusal (`scripts/check_python_tests.sh` agrees with CPython). Mutation
check: dropping the negation on the bool test makes that test fail. Not run: SV-COMP, Bitwuzla, the full python label
(`dynamic_type_scalar_tag_list_*` tests need more than the 10-minute cap on this 4-core box), `--goto-functions-only` diff,
clang-format 23 (local is 18; touched hunks are clean).

## 197. The inexact number-join check reads the IREP2 type (2026-12-16)

`stored_exactly` in `converter_expr.cpp` tested `is_floatbv()` on a legacy type. It now takes a `type2tc`:
`reject_inexact_number_join` passes the type it already migrated from `expr.type()`, and the two double checks pass
`migrate_type(double_type())`. Same decisions, so the refusal is unchanged.

Evidence, Z3 only: unit tests 1063/1063; the 97 `github_8418*`, `github_8971*`, `github_11093*`, `github_9936*` and
`dynamic_type_scalar_tag_augassign*` regression tests pass. New `github_8418_loop_inexact_float_join_unsupported` pins
the "float is not stored exactly" refusal, which no test reached; inverting that condition makes it fail. Not run:
SV-COMP, Bitwuzla, the full python label, `--goto-functions-only` diff, clang-format 23 (local is 18; touched hunks are
clean).
## 198. The string-method constant decoding reads the IREP2 type (2026-12-16)

The eleven `binary2integer(c.value().as_string(), c.type().is_signedbv())` sites in `string_method_handler.cpp`
(affix-tuple match, `lstrip`, `strip`, `rstrip`, `replace` count) now share one file-local `constant_int_value`, which
reads `is_signedbv_type` of `python_expr::scalar_probe_type`. Same type ids; a nil type migrates as the empty type and
decodes unsigned, as the legacy nil did. Every operand is a constant, so `migrate_type` sees a type `migrate_expr` would
also see. The same sites in `string_handler.cpp` and `python_math.cpp` are not moved here.

Evidence, Z3 only: unit tests 1064/1064; the 82 `string-replace|replace_count|strip` tests and the 32
`startswith|endswith|affix|strip` `regression/python` tests pass. No test was added: the sign flag does not change any
observable result at these sites (a char is narrowed to `char` afterwards, and a `-1` or `2^32-1` count both mean replace
all), so inverting it fails nothing. The change rests on equivalence, not on a pinning test. Not run: SV-COMP, Bitwuzla,
the full python label, `--goto-functions-only` diff, clang-format 23 (local is 18; touched hunks are clean).

## 199. The string-handler constant decoding reads the IREP2 type (2026-12-16)

The four `binary2integer(c.value().as_string(), c.type().is_signedbv())` sites in `string_handler.cpp`
(`extract_constant_char_values`, `get_string_size`, `extract_string_from_array_operands`, `handle_string_membership`)
now use a file-local `constant_int_value` that reads `is_signedbv_type` of `python_expr::scalar_probe_type`, the helper
entry 198 added to `string_method_handler.cpp`. Same type ids; a nil type decodes unsigned as before. The `python_math.cpp`
and `converter_*.cpp` sites are not moved here.

## 200. The python_math constant decoding reads the IREP2 type (2026-12-16)

The five `binary2integer(<const>.value().as_string(), <const>.type().is_signedbv())` sites in `python_math.cpp`
(`handle_floor_division`, `handle_modulo`, `promote_int_to_float`) now use a file-local `constant_int_value` that reads
`is_signedbv_type` of `python_expr::scalar_probe_type`, the helper entries 198 and 199 use. Same type ids; a nil type
decodes unsigned as before. The `converter_stmt.cpp`, `converter_compare.cpp` and `string_handler.cpp:1717` sites are not
moved here.

Evidence, Z3 only: the 55 `python` tests matching `floor|modulo|promot` pass. Inverting the signed flag in the helper
fails none of them and `-7 // 2`, `-7 % 3` still verify, so the change rests on equivalence, not on a pinning test (the
sites are reached only for literals the frontend has not already folded). Not run: SV-COMP, Bitwuzla, full python label
(a parallel run was OOM-killed), `--goto-functions-only` diff, coverage gate.

## 201. The function_call constant decoding reads the IREP2 type (2026-12-17)

The three `binary2integer(<const>.value(), <const>.type().is_signedbv())` sites in `function_call/` (the `as_int`
lambda of three-argument `pow`, `eval_const_int` and `eval_const_str`) now read `is_signedbv_type` of
`python_expr::scalar_probe_type`, as `str_conv.cpp` and entries 198 to 200 do. Same type ids; a nil type decodes
unsigned as before. Every operand is a constant of an integer, bool or 8-bit element type, so `migrate_type` sees a type
`migrate_expr` would also see. The sites in `converter_*.cpp` and `string_handler.cpp:1717` belong to the open entry-199
and 200 work and are not moved here.

Evidence, Z3 only: unit tests 1064/1064; the 22 `sorted_tuple*`, `pow_*` and `github_7557` python tests pass. No test
was added: negative literals reach these sites as unary minus over a positive constant, and the string path casts the
decoded value back to `char`, so inverting the flag at all three sites fails none of them (checked on `pow(-2, 3, 5)`,
`sorted` over negative tuple components, and the same files). The change rests on equivalence, not on a pinning test.
Not run: SV-COMP, Bitwuzla, the full python label (a parallel run exceeded the 10-minute cap and was OOM-killed),
`--goto-functions-only` diff, coverage gate, clang-format 23 (local is 18).
## 202. The constant-argument and constant-return tests in converter_funcall read the IREP2 type (2026-12-17)

The three `type().is_unsignedbv() || type().is_signedbv()` tests in `converter_funcall.cpp` (`resolve_function_call`
for an identity-function argument, and the two returns in `get_function_constant_return`) now call `is_bv_type` on
`python_expr::scalar_probe_type`, the helper entries 197 to 200 use. Each test is still guarded by `is_constant()` and
follows the array tests, so only a non-array constant reaches it. A nil type probes as `empty` and is not a bv, as
before. One difference in type ids: `migrate_type` maps a `c_enum` or `incomplete_c_enum` type to `signedbv`, so such a
constant would now be accepted where it was refused. The Python frontend builds no `c_enum` type, so no input reaches
that case; it is recorded here rather than assumed away.

Evidence, Z3 only: `--goto-functions-only` output of the first 1500 `regression/python` directories is identical
before and after, apart from timing lines, temporary-directory names and the run-to-run order of `ESBMC_compvar_N` and
`ESBMC_unpack_temp_N` names (the baseline binary differs from itself on those). Forcing the helper to `false` changes the
output of none of the same 1500, so no test pins these sites and none was added (a test that survives the mutation
would not pin anything). Not run: SV-COMP, Bitwuzla, the remaining regression directories, coverage gate. The
`converter_stmt.cpp`, `converter_compare.cpp`, `builtins.cpp:2023` and `string_handler.cpp:1717` sites are not moved
here.
## 202. One shared constant_int_value reads the IREP2 type (2026-12-16)

`python_expr::constant_int_value` (`python_expr_builder.{h,cpp}`) replaces the three file-local copies entries 198-200
added to `string_method_handler.cpp`, `string_handler.cpp` and `python_math.cpp`. It moves the remaining three
`binary2integer(<const>.value().as_string(), <const>.type().is_signedbv())` sites to it: `converter_stmt.cpp`
(int-to-float promotion of a constant RHS), `converter_compare.cpp` (folded constant index) and
`string_handler.cpp::constant_to_string`. Same type ids; a nil type decodes unsigned as before. No
`binary2integer(..., ...is_signedbv())` site remains under `src/python-frontend`.

## 203. The numpy scalar type tests read the IREP2 type (2026-12-17)

The seven `type().is_floatbv()`, `is_bool()`, `is_signedbv()` and `is_unsignedbv()` tests left in
`numpy_call_expr.cpp` (absolute/fabs, a bool element, a float target, the `mean` cast, the overflow-check operand, and
the two `size_expr` tests for `np.full`-style and shape arguments) now call `is_floatbv_type`, `is_bool_type` and
`is_bv_type` on `python_expr::scalar_probe_type`, as entries 193 to 202 do. A nil type probes as `empty` and fails every
test, as before. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of the 54 `regression/python` tests that mention numpy is identical
before and after (apart from `__file__` temporary-directory names); those 54 and the 1065 unit tests pass. Inverting
each site in turn changes the verdict of no existing test. Only the `absolute`/`fabs` float test is pinned, by the new
`irep2_numpy_float_abs{,_fail}` (inverting it makes ESBMC segfault and both fail). The other six rest on equivalence, not
on a pinning test. Not run: Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 204. The builtins scalar type tests read the IREP2 type (2026-12-17)

Eleven `type().is_floatbv()`, `is_signedbv()`, `is_unsignedbv()` and `is_bool()` tests in `function_call/builtins.cpp`
(symbolic-power check, three-argument `pow`, `abs` of a bool, `type()` of an int, `is_int_like`, and the float tests of
`min`/`max` and lambda results) now call `is_floatbv_type`, `is_bv_type`, `is_bool_type` and `is_signedbv_type` on
`python_expr::scalar_probe_type`, as entries 193 to 203 do. A nil type probes as `empty` and fails every test, as before.
Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The sites that
read a width (`to_signedbv_type(t).get_width()`) and the `subtype()` tests are not moved here.

Evidence, Z3 only: `--goto-functions-only` output of 858 `regression/python` directories whose `main.py` mentions
`pow`, `min`, `max`, `abs`, `type(`, `sorted` or `lambda` is identical before and after, apart from `__file__`
temporary-directory arrays; 1065 unit tests pass. Inverting every moved test at once makes `abs(True)` abort with a Z3
sort error, `max(1, 2.5)` fail and `pow(2, 3, 5)` raise TypeError; the new `irep2_builtins_abs_bool`,
`irep2_builtins_minmax_mixed` and `irep2_builtins_pow_mod_int` (each with a `_fail` twin) pin those three. The remaining
sites rest on equivalence, not on a pinning test. Of the `power|min|max|abs|sorted` python tests run, `power5-fail` and
`sorted4_fail` need `--bitwuzla` (not built here) and `power21_fail` is killed for memory on the unmodified binary too.
Not run: Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18; only changed hunks
formatted).

## 205. The python_math integer and float type tests read the IREP2 type (2026-12-17)

The remaining `type().is_signedbv()`, `is_unsignedbv()` and `is_floatbv()` tests in `python_math.cpp`
(`try_fold_int_constant`, `try_resolve_constant_double`, `promote_to_double_if_needed`, `handle_power`,
`handle_floor_division`, `handle_modulo`, `promote_int_to_float`, the divmod path and the tuple-power member casts) now
go through three file-local helpers over `python_expr::scalar_probe_type`, as entries 193 to 203 do. The two leftover
`binary2integer(..., is_signedbv())` sites use `python_expr::constant_int_value`. A nil type probes as `empty` and fails
every test, as before. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds
none. The `is_bool()` and `type_utils::is_integer_type` tests in the same file are not moved here.

Evidence, Z3 only: `--goto-functions-only` output of 2585 `regression/python` directories (those mentioning `//`, `%`,
`**`, `pow`, `math`, `float`, `round`, `floor`, `ceil` or `int(`) is identical before and after, apart from timing lines,
temporary-directory names and address-derived `unpack_N` names. Unit tests 1065/1065. 99 `pow_`, `floor`, `modulo`,
`divmod` and `promot` python tests pass. Making the integer test always false fails six of them
(`divmod_untyped_param{,_fail}`, `github_10243_bool_divisor_divmod_fail`, `github_1964_pow_overflow`,
`bool_ctor_symbolic_pow_mod{,_fail}`) and making the float test always false fails 25. Inverting the signedness helper
fails none, so the signed-flag uses rest on equivalence, not on a pinning test. `complex_pow_*` tests exhaust memory
with Z3 under `--fp2bv` for the unmodified binary as well. Not run: Bitwuzla, the full python label, SV-COMP, coverage
gate, clang-format 23 (local is 18; only the changed hunks were formatted).

## 206. The nditer dtype kind and width tests read the IREP2 type (2026-12-17)

`dtype_kind` and `dtype_width` in `numpy_nditer.cpp` (used by `can_cast` and the `op_dtypes` error text) now call
`is_bool_type`, `is_floatbv_type` and `is_unsignedbv_type` on `python_expr::scalar_probe_type`, as entries 193 to 205
do. The width itself is still read off the legacy type. A nil type probes as `empty` and fails every test, as before.
Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The
`is_*()` tests in `numpy_dtype.cpp` are not moved here: `numpy_dtype_of_element` is also called on array and struct
leaf types, which this entry did not audit for `migrate_type`.

Evidence, Z3 only: `--goto-functions-only` output of the 80 `regression/numpy` directories that mention `nditer` is
identical before and after, apart from timing lines and `__file__` temporary-directory arrays. Unit tests 1065/1065; the
191 `regression/numpy` tests matching `nditer`, `nd_view` and `ndarray_argmin` pass. `nditer_can_cast_kinds_{success,fail}`
pin the bool, unsigned and float branches of `dtype_kind` through `casting="safe"` (bool to int8, uint8 to int16 allowed;
uint8 to int8, int64 to uint64 and float64 to float32 refused). Inverting the three `dtype_kind` tests makes the success
test fail, as well as `nditer_dtype_alias_edge` and `nditer_invalid_op_dtype_fail`. The `dtype_width` bool test rests on
equivalence. Not run: Bitwuzla, the full numpy label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 207. The type handler's scalar kind tests read the IREP2 type (2026-12-17)

`type_handler::get_python_type_name` and `type_handler::is_numeric_scalar_type(const typet &)` now probe
`python_expr::scalar_probe_type` and test the IREP2 kind, as entries 193 to 206 do. The `typet` overload of
`is_numeric_scalar_type` delegates to the existing `type2tc` overload instead of repeating its logic. A nil type probes as
`empty` and fails every test, as before. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the
Python frontend builds none. The `is_char_storage` array and pointer tests in the same functions are not moved here.

Evidence, Z3 only: `--goto-functions-only` output of 500 `regression/python` directories (a fixed sample of those
mentioning `TypeError`, `type(`, `isinstance` or string concatenation) is identical before and after, apart from
`__file__` and `unpack_temp_N` names. Making the `typet` overload of `is_numeric_scalar_type` always false fails the
retype and rebind tests (`retype_str_in_function`, `int_from_split_rebind`, `github_4774_chained_retype` and nine more).
No existing test pinned the operand names in `get_python_type_name`: swapping the bool, float and int names left all ten
tests that mention `unsupported operand` passing. `irep2_type_name_typeerror{,_fail}` pin them through
`--goto-functions-only` and both fail under that swap. Not run: Bitwuzla (the `bitwuzla` package is unavailable here),
the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18; only changed hunks formatted).

## 208. The tuple membership cast reads the IREP2 type (2026-12-18)

`tuple_handler::member_equality` decided whether to cast an int or bool tuple element to the `Any` (`void *`) left operand
with `type_utils::is_integer_type` and `is_bool()` on the legacy type. It now tests `python_expr::scalar_probe_type` with
`is_bv_type` and `is_bool_type`, as entries 193 to 207 do. A nil type probes as `empty` and fails both tests, as before.
Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The
`lhs_is_any`, `lhs_is_string` and `comp_is_string` pointer and array tests are not moved here. The `is_number` test in
`freeze_numpy_view_operand` is also left: it admits `complex` and `fixedbv`, which the IREP2 kinds do not map one to one.

Evidence, Z3 only: `--goto-functions-only` output of the 23 `regression/python` directories containing `in (` or `not in (`
is identical before and after, apart from the `esbmc-python-astgen` temporary-directory names. Making the branch never
taken fails `irep2_tuple_any_member{,_fail}` and `github_12308_any`. `irep2_tuple_any_member{,_fail}` pin the bool element
branch, which no earlier test reached. Unit tests 1065/1065; 87 python tuple and membership tests pass. Not run: Bitwuzla,
the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 209. The call builder's scalar tests read the IREP2 type (2026-12-18)

`is_snapshottable_scalar` (the `__ESBMC_old` operand check) and `function_call_builder::is_scalar_len_operand` in
`function_call/builder.cpp` now probe `python_expr::scalar_probe_type` and test the IREP2 kind, as entries 193 to 207 do.
A nil type probes as `empty` and fails every test, as before. Same type ids, except that `migrate_type` maps a `c_enum`
to `signedbv`; the Python frontend builds none. The tagged-object comparison in `is_scalar_len_operand` stays legacy: it
compares a whole struct type, not a kind.

Evidence, Z3 only: `--goto-functions-only` output of 491 `regression/python-contracts` and `regression/python`
directories (all contract tests plus the first 400 python tests that call `len(`) is identical before and after, apart
from timing lines, `__file__` and `unpack_temp_N` names. `regression/python-contracts` 91 of 91 pass. Making
`is_snapshottable_scalar` always false fails the twelve `old_*` contract tests that snapshot an int, float or bool; making
the integer test in `is_scalar_len_operand` false fails `github_9336_{imported,local,package}_len_fail`. No test was
added: both existing groups pin the changed branches. Not run: Bitwuzla (not built here, so `list_extend_str_len{,_fail}`
fail on master as well), the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18, which reflows
unrelated hunks; the changed lines were formatted by hand).

## 209. `get_python_type_name` drops its legacy string test (2026-12-18)

The `(array || pointer) && is_char_storage(subtype)` test in `type_handler::get_python_type_name` is removed. It read the
legacy type and returned "str", which the fall-through `type_to_string` already returns for the same inputs through the
same `is_char_storage` test, and nothing between the two can match a character array or pointer (the complex test
precedes it; the tuple and dict tests need a struct). Removing it leaves one fewer legacy kind reader; output is the same.

Evidence, Z3 only: `--goto-functions-only` output of 300 `regression/python` directories (those mentioning `TypeError`,
`type(`, `isinstance` or `unsupported operand`) is identical before and after, apart from timings, `__file__`,
`unpack_temp_N` and the temporary astgen directory. `irep2_type_name_str_operand{,_fail}` pin the 'str' name of an array
operand and of a pointer parameter. Disabling the array test in `type_to_string` fails the existing typeerror test and the
new one; disabling its pointer test fails the new one only. Unit tests pass 1065/1065; 27 typeerror and irep2 python
tests pass. Not run: Bitwuzla, the full python label (it exceeds the memory of this environment), SV-COMP, coverage gate,
clang-format 23 (local is 18; the change deletes lines only).

## 210. The list `in` and tuple-read scalar tests read the IREP2 type (2026-12-18)

`python_list::contains` decided whether to read an `Any` item as the list's int element type with
`type_utils::is_integer_type` on the legacy type, and `python_list::recorded_tuple_type_or` looked for a bool member with
`is_bool()`. Both now probe `python_expr::scalar_probe_type` and test `is_bv_type` and `is_bool_type`, as entries 193 to 209 do.
Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The pointer-subtype
test in `is_bytes_param_pointer` is left legacy: it runs on any pointer parameter, and migrating an arbitrary subtype there
would add a `migrate_type` call on types the frontend has not so far migrated.

Evidence, Z3 only: `--goto-functions-only` output of 753 `regression/python` directories (those with `in`, tuples, bytes or
bool literals) is identical before and after, apart from timings, `__file__`, and the `compvar`, `unpack_temp` and `unpack`
address-derived names. `irep2_list_any_int_in{,_fail}` pin the `Any`-in-int-list read; making the branch never taken turns the
first into a false FAILED. `irep2_list_tuple_bool_layout` pins the struct layout kept for a bool-carrying tuple; making the
bool test return false changes the layout and fails it. Found, not fixed: a variable-index read of a list of `(str, bool)`
tuples (`i = 0; t = data[i]; assert t[1]`) ends in an uncaught `symbolic_type_excp` on master as well. Unit tests 1065/1065; 357
python tuple, bytes_param and any tests pass. Not run: Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23
(local is 18, which reflows unrelated hunks; the changed lines were formatted by hand).

## 211. Math and unary scalar tests read the IREP2 type (2026-12-18)

`python_math::handle_float_division` and `promote_int_to_float`, `python_math::handle_ldexp`, and
`unary_numeric_type` in `converter_unop.cpp` tested the legacy kind with `type_utils::is_integer_type` and `is_bool()`.
They now probe `python_expr::scalar_probe_type` and test `is_bv_type` and `is_bool_type`, as entries 193 to 208 do. A nil
type probes as `empty` and fails every test, as before. Same type ids, except that `migrate_type` maps a `c_enum` to
`signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of 330 `regression/python` directories (those with `ldexp`, `math.`,
a division, a unary minus or `~`, or `not`) is identical before and after, apart from the nondeterministic
`ESBMC_compvar_N` numbering in three dictcomp tests, which also differs between two runs of the same binary. Making the
`ldexp` test always reject fails `math36_ldexp` and `irep2_ldexp_bool_exp`. Making the three other tests always false
changes the GOTO output of 16 or more of those directories, but no existing verdict, so those three sites are pinned by the
GOTO diff and not by a test. `irep2_ldexp_bool_exp` does not reach the bool branch of `handle_ldexp`: a bool exponent is
converted before the call, so that branch is not pinned either. Unit tests 1065/1065; 64 python math, division, casting and
unary tests pass. Not run: Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 212. Dynamic-type scalar tests read the IREP2 type (2026-12-18)

`scalar_kind` and `dynamic_type_handler::module_name_payload` tested the legacy kind with `type_utils::is_integer_type`,
`is_bool()` and `is_floatbv()`. They now probe `python_expr::scalar_probe_type` and test `is_int_or_bool_type`,
`is_signedbv_type`, `is_unsignedbv_type` and `is_floatbv_type`, as entries 193 to 211 do. Same type ids, except that
`migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of 1000 `regression/python` directories (every third one whose `main.py`
has `class`, `__name__` or ` is `) is identical before and after, apart from timings, `__file__`, `unpack`, `compvar` and
temporary paths. Making the `module_name_payload` test always reject fails `github_9348_module_name_float`. `scalar_kind` was
pinned by no test: `irep2_scalar_kind_self_{int,float}{,_fail}` return `self.n` or a str from one method, and making the int
arm or the float arm of `scalar_kind` never taken turns the matching success test into a false FAILED. The two other
`type_utils::is_integer_type` uses in `python_list` and `builtins.cpp` are left for a later entry. Not run: Bitwuzla, the full
python label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 213. The three-argument `pow` constant fold reads the IREP2 type (2026-12-18)

The `as_int` lambda in `function_call_expr::handle_pow` decided whether a constant operand is an integer with
`type_utils::is_integer_type` on the legacy type. It now probes `python_expr::scalar_probe_type` and tests
`is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 212 do, and probes only constants. Same type ids, except that
`migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The other use named in entry 212, the
pointer-subtype test in `python_list::is_bytes_param_pointer`, stays legacy for the reason given in entry 210.

Evidence, Z3 only: `--goto-functions-only` output of the 28 `regression/python` directories whose `main.py` calls `pow(` is
identical before and after, apart from timings, `__file__`, `compvar` and `unpack` names. Making the constant test never
taken fails `irep2_builtins_pow_mod_int` (a false FAILED on `NotImplementedError`), `pow_builtin` and `github_7557`; the
`_fail` pair expects FAILED and so passes under that mutation too. Unit tests 1067/1067. Not run: Bitwuzla (not built here),
the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18, which reflows unrelated hunks; the changed
lines match its output).

## 214. The range-membership operand test reads the IREP2 type (2026-12-18)

`arithmetic_range_operand` in `converter_binop.cpp` decided whether `x in range(...)` can be evaluated arithmetically with
`type_utils::is_integer_type` on the legacy type of `x`. It now probes `python_expr::scalar_probe_type` and tests
`is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 213 do, and probes only a symbol or constant. Same type ids,
except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of the 337 `regression/python` directories whose `main.py` has ` in range(`
is identical before and after, apart from timings and `typed_dict_defaultdict{,_fail}`, whose output also differs between two
runs of the same binary. Making the integer test always reject fails `irep2_range_member_int` (the range of a million elements
hits the expansion limit) and `github_8199`; making it always accept fails `irep2_range_member_float{,_fail}` (a float would be
lowered to the integer bounds check, so `1.5 in range(3)` would hold). Unit tests and the python label: see the PR. Not run:
Bitwuzla (not built here), SV-COMP, coverage gate, clang-format 23.

## 215. The listed-class index test reads the IREP2 type (2026-12-18)

`listed_class_value` in `converter_compare.cpp` lowers `[A, B][i]` to a runtime class value only when `i` is an integer. It
tested `type_utils::is_integer_type` on the legacy type; it now probes `python_expr::scalar_probe_type` and tests
`is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 214 do. Same type ids, except that `migrate_type` maps a
`c_enum` to `signedbv`; the Python frontend builds none. A bool index stays refused, as before (pinned by
`irep2_listed_class_index_bool_unsupported`).

Evidence, Z3 only: `--goto-functions-only` output of the 187 `regression/python` directories whose `main.py` contains `][`
is identical before and after, apart from timings and the random temporary path in `__file__`. Making the test always reject
fails `irep2_listed_class_index{,_fail}` and `github_9800_listed`; making it always accept fails
`irep2_listed_class_index_bool_unsupported`. Not run: Bitwuzla, the full python label (the 187-directory subset only), SV-COMP,
coverage gate, clang-format 23 (local is 18; the diff is clean under it).

## 216. The bin, hex and oct operand test reads the IREP2 type (2026-12-19)

`handle_base_conversion` in `function_call/str_conv.cpp` raises `TypeError` for a `bin`, `hex` or `oct` argument that is not
an integer literal and is not integer-typed. It tested `type_utils::is_integer_type` on the legacy type; it now probes
`python_expr::scalar_probe_type` and tests `is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 215 do. Same type
ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. A float or bool operand is
still refused with `TypeError`.

Evidence, Z3 only: the unit suite (1067) and 80 python and esbmc tests matching base_conversion, bin, hex, oct and casting pass.
Making the test always reject fails `irep2_base_conversion_operand`; making it always accept fails
`irep2_base_conversion_float_operand_fail`. Not run: Bitwuzla, a before/after `--goto-functions-only` diff, the full python label,
SV-COMP, coverage gate, clang-format 23 (local is 18; the touched hunk is clean under it).

## 217. The chr operand test reads the IREP2 type (2026-12-19)

`handle_chr_conversion` in `string/string_handler.cpp` converts a float or bool `chr()` argument to an integer and refuses
anything else. Its "already an integer" test used `type_utils::is_integer_type` on the legacy type; it now probes
`python_expr::scalar_probe_type` and tests `is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 216 do. Same type
ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. A str operand is still refused
with `chr() argument must be an integer`.

Evidence, Z3 only: making the test always reject fails `irep2_chr_operand` (an int operand is refused); making it always
accept fails `irep2_chr_str_operand_fail` (a str operand is no longer refused). Unit tests and the chr/ord subset of the python
label: see the PR. Not run: Bitwuzla, a before/after `--goto-functions-only` diff, the full python label, SV-COMP, coverage
gate, clang-format 23 (local is 18).

## 218. The call-number kind reads the IREP2 return type (2026-12-19)

`python_converter::call_number_kind` in `converter/converter_expr.cpp` answers "int" or "float" for a call whose callee's
converted definition returns a number. It tested the legacy `return_type()` with `is_floatbv`, `type_utils::is_integer_type`
and `is_bool`; it now reads `ret_type` of the migrated callee type and tests `is_floatbv_type`, `is_bv_type` and
`is_bool_type`. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: making the float test never match, or the integer test never match, changes `github_9936_from_import_refused`
from the "int or a float depending on the path" refusal to `VERIFICATION FAILED`, so the existing 9936 tests pin both
branches and no new test was added. The bool branch is not observable: removing it leaves `github_9936_*` and a bool/int
and a bool/float mix of imported functions unchanged, so it is not pinned. Unit suite 1067/1067 and `github_9936_*` and `github_10700_*` 13/13 pass. Not run: Bitwuzla, a before/after
`--goto-functions-only` diff, the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18).

## 219. The `int()` conversion's integer test reads the IREP2 type (2026-12-19)

`string_handler::handle_int_conversion` returns an `int()` argument unchanged when it is already an integer. It tested
`type_utils::is_integer_type` on the legacy type; it now probes `python_expr::scalar_probe_type` and tests `is_signedbv_type`
and `is_unsignedbv_type`, as entries 193 to 218 do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`;
the Python frontend builds none. A float, bool, str and tagged-scalar argument still take their own branches.

Evidence, Z3 only: `--goto-functions-only` output of the 139 `regression/python` directories whose `main.py` calls `int(` is
identical before and after, apart from timings, `__file__`, `unpack`, `compvar` and temporary paths. Making the test never
match changes the GOTO (`ASSIGN y=(signed long int)x` instead of `y=x`) but no verdict, because Python `int` and the
fall-through `int_type()` are both 64-bit signed, so no test was added; the site is pinned by the GOTO diff only. Unit tests
1069/1069; 58 `regression/python/int*` and `input*` tests pass. Not run: Bitwuzla, the full python label, SV-COMP, coverage
gate, clang-format 23 (local is 18; the changed lines are clean under it).

## 220. The str-plus-char promotion's integer tests read the IREP2 type (2026-12-19)

`string_handler::handle_string_concatenation_with_promotion` promotes a single-char operand next to a str. Both tests
(`rhs` for `str + c`, `lhs` for `c + str`) used `type_utils::is_integer_type` on the legacy type; they now probe
`python_expr::scalar_probe_type` and test `is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 219 do. Same type ids,
except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of the two new tests is identical to master's apart from timings. Making
either test never match changes the GOTO of `str_concat_char_lhs` (50 lines) but no verdict on either side, because the code
after the promotion handles the unpromoted operand, so the tests `str_concat_char_{lhs,rhs}{,_fail}` pin the site by reaching it
(an instrumented build printed a hit for `s[1] + s` and `s + s[1]`), not by a mutation that flips a verdict. Unit tests
1069/1069; the 466 `regression/python` tests matching `str_concat`, `concat` or `string` pass. Not run: Bitwuzla, the full
python label (killed by the memory limit), SV-COMP, coverage gate, clang-format 23 (local is 18; the changed lines are clean
under it).

## 221. The int-to-str conversion tests read the IREP2 type (2026-12-19)

`string_handler::constant_to_string` folds `str(<int constant>)` and `string_handler::convert_to_string` lowers a non-constant
int to `__python_int_to_str`. Both tested `type_utils::is_integer_type` on the legacy type; they now probe
`python_expr::scalar_probe_type` and test `is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 220 do. Same type ids,
except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of the 569 `regression/python` directories whose `main.py` contains `str(`,
`f"` or `f'` is identical before and after, apart from the temporary path in `__file__`, address-derived `unpack` names and the
`compvar` order, which differs between two runs of the same binary (`github_5444_dictcomp_return`). Making the runtime test never
match fails `fstring_symbolic_int` (FAILED instead of SUCCESSFUL), `fstring_fail` and `fstring`. Making the constant test never
match changes no verdict, because the runtime path computes the same string, so that site is pinned by the GOTO diff only and no
test was added. Unit tests 1069/1069; 62 of the 159 `regression/python` tests matching `fstring`, `float_to_str`,
`github_10700` and `dynamic_type_scalar` passed before the time cap, none failed. Not run: Bitwuzla (not built here), the full
python label, SV-COMP, coverage gate, clang-format 23 (local is 18; the changed lines are clean under it).

## 222. `build_repr` and `get_string_size` read the IREP2 type (2026-12-19)

`string_handler::build_repr` chose `convert_to_string` for a bool, an int, a float or a list by testing the legacy type, and
`string_handler::get_string_size` sized an integer constant the same way. Both now probe `python_expr::scalar_probe_type` and
test `is_bool_type`, `is_bv_type` and `is_floatbv_type`, as entries 193 to 221 do. Same type ids, except that `migrate_type`
maps a `c_enum` to `signedbv`; the Python frontend builds none. The char check that precedes the `build_repr` test and the list
comparison stay on the legacy type: `is_char_type` reads the `#cpp_type` annotation, which `migrate_type` drops, and the list
type is compared as a whole.

Evidence, Z3 only: `--goto-functions-only` output of the 490 `regression/python` directories whose `main.py` contains `repr(`,
`f"`, `f'`, `!r`, `format(`, `str(` or `%r` is identical before and after, apart from timings, the temporary path in `__file__`
and address-derived `ESBMC_unpack_temp_*` names. Making the `build_repr` test never match fails `builtin_repr_int_float`,
`github_7559_float`, `github_7559_nonfinite`, `github_7559_runtime` and `str_repr_shortest_repr`. Making the `get_string_size`
test never match changes no verdict in that set, so that site is pinned by the GOTO diff only and no test was added. Of those 490
tests, 485 pass with the change, 2 are skipped (cvc5) and 2 did not finish inside the time cap; `esbmc-module-nondet5` needs
Bitwuzla (not built here) and fails identically on master. Unit tests 1069/1069. Not run: Bitwuzla, SV-COMP, coverage gate,
clang-format 23 (local is 18; the changed lines are clean under it).

## 223. The str.join item test reads the IREP2 type (2026-12-20)

`is_non_str_join_item` in `string/string_handler.cpp` decides whether a `str.join` element is known to make `join()` raise.
It tested the legacy type with `is_bool`, `is_floatbv` and `type_utils::is_integer_type`; it now probes
`python_expr::scalar_probe_type` and tests `is_bool_type`, `is_floatbv_type` and `is_bv_type`, as entries 193 to 222 do. The
char exclusion still reads the legacy type. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python
frontend builds none.

Evidence, Z3 only: `--goto-functions-only` output of the 107 `regression/python` directories whose `main.py` calls `.join(` is
identical to master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary paths. Making the three type tests
never match changes no verdict, because the compile-time `TypeError` is also raised by the `__python_str_join` assertion at run
time with the same message, so the site is pinned by the GOTO diff only and no test was added. Separately, `x = None; ",".join([x,
"b"])` verifies successfully on master and here, since only a `None` literal is recognised; not touched. Those 107 tests pass;
unit tests 1069/1069. Not run: Bitwuzla (not built here), the full python label, SV-COMP, coverage gate, clang-format 23 (local
is 18; the changed lines are clean under it).

## 224. The boolop guard and the type-category tests read the IREP2 type (2026-12-20)

`python_converter` tested the legacy type in two places in `converter_binop.cpp`: the `plain_cond` test that lets
`emit_guarded_boolop` handle a bool, float or integer condition, and the "numeric" arm of `get_python_type_category`. Both now
probe `python_expr::scalar_probe_type` and test `is_bool_type`, `is_floatbv_type`, `is_signedbv_type` and `is_unsignedbv_type`,
as entries 193 to 223 do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds
none. `is_complex_type` and the string/char checks that precede it stay on the legacy type.

Evidence, Z3 only: `--goto-functions-only` output of the 1 583 `regression/python` directories whose `main.py` contains
`<operand> and|or ` is identical before and after, apart from timings, `__file__` and temporary paths. Making the `plain_cond`
test never match changes the GOTO of 6 of the first 150 of those programs but no verdict in the 410 boolop, logical, compare,
`_eq`, `and_`, `_or`, truthy and mixed tests, so that site is pinned by the GOTO diff only and no test was added. Making the
category test never match fails `class_copy_str_mixed_fail`, `cross_type_eq_bytes_int`, `cross_type_eq_dict_int`,
`cross_type_eq_float_bytes` and `github_10289_char_operand_typeerror`. 473 regression tests matching those name patterns pass
Unit tests 1071/1071. (The `dynamic_type*`, `dict_splat*` and `list_eq` ones are excluded: they do not finish in 60 s on master either). Not run:
Bitwuzla, SV-COMP, coverage gate, clang-format 23 (local is 18; the changed lines are clean under it).

## 225. The read-ahead and closure-cell type tests read the IREP2 type (2026-12-20)

`is_read_ahead_type` (`converter_binop.cpp`), which decides whether `snapshot_left_operand` copies the left operand before a
right operand that may rebind it, and `is_cell_type` (`converter_funcdef.cpp`), which decides whether a closure's free
variable becomes a cell, tested the legacy type for bool, signed and unsigned integers, floats and (in `is_cell_type`) fixed-point
types. Both now probe `python_expr::scalar_probe_type` and test `is_bool_type`, `is_signedbv_type`, `is_unsignedbv_type`,
`is_floatbv_type` and `is_fixedbv_type`, as entries 193 to 224 do. Same type ids, except that `migrate_type` maps a `c_enum` to
`signedbv`; the Python frontend builds none. The pointer, `void`, code and string tests stay on the legacy type.

Evidence, Z3 only: `--goto-functions-only` output of the 367 `regression/python` directories whose `main.py` contains
`nonlocal`, `lambda` or a binary operator whose right operand is a call is identical to master's, apart from timings, `__file__`,
`unpack`, `compvar` and temporary paths. Making the `is_read_ahead_type` scalar tests never match fails
`chained_compare_rebind_order_{fail,success}`, `github_10559_lambda_param_shadows` and `github_10559_returned_lambda_copies`.
Making the `is_cell_type` scalar tests never match fails `github_12207`, `github_12207_own_value_fail` and
`github_8410_lambda_capture`. Unit tests 1071/1071. `complex_pow_float_exponent` (THOROUGH, `--fp2bv`) is killed for memory
in this container with and without the change. Only part of the 367 tests ran against the unmutated binary inside the time cap,
and none failed apart from that one. Not run: Bitwuzla (not built here), the full python label, SV-COMP, coverage gate,
clang-format 23 (local is 18; the changed lines are clean under it).

## 226. The element-type registry reads scalar kinds from the IREP2 type (2026-12-20)

`element_type_registry.cpp` told integer, float and number element types apart with `is_signedbv()`, `is_unsignedbv()`,
`is_floatbv()` and `is_bool()` on the legacy `typet`: `is_integer_type`, the new file-local `is_float_type`, and the
`is_number` test in `mixes_str_and_number`. They now probe `python_expr::scalar_probe_type` and test `is_signedbv_type`,
`is_unsignedbv_type`, `is_floatbv_type` and `is_bool_type`, as entries 193 to 225 do. Same type ids, except that
`migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The string tests stay on the legacy type.

Evidence, Z3 only: `--goto-functions-only` output of the 841 `regression/python` directories whose `main.py` contains
`.sort(`, `sorted(`, `random.`, `min(`, `max(`, `.count(` or `.index(` is identical to master's, apart from timings, `__file__`
and the pointer-valued names of `unpack_temp_`/`compvar` temporaries (68 of them error out the same way on both). Making
`is_integer_type` and `is_float_type` never match fails `dict_mixed_value`, `github_10322_mixed` and
`github_9956_inline_mixed_unsupported`. The 304 python tests matching `sort|random|mixed|choice|shuffle|heapq`: all that
finished in the time cap pass except `heapq_import`, `heapq_kheapsort_reduced` and `sorted4_fail`, which need Bitwuzla
(not built here). Unit tests 1071/1071. Not run: Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23
(local is 18; the changed lines are clean under it).

## 227. The dynamic-type float tests read the IREP2 type (2026-12-20)

`dynamic_type_handler.cpp` tested the legacy type with `is_floatbv` at four sites: the literal in a tagged-versus-literal
comparison (`float_literal`), the target of `build_numeric_conversion` (`to_float`), and the two operands of the guard that
refuses tagged arithmetic when a tag may hold a float. Each now tests `is_floatbv_type(scalar_probe_type(...))`, as entries 193
to 226 do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. The guard
keeps its `!lhs_tagged` and `!rhs_tagged` short circuit, so the probe never sees a tagged struct. The unsupported-construct
refusal is unchanged.

Evidence, Z3 only: `--goto-functions-only` output of the 391 `regression/python` directories named `*dynamic_type*`, `*tagged*` or
`*optional*` is identical to master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary paths. Seven tests
were added (`dynamic_type_tag_eq_float_literal_fail`, `dynamic_type_tag_ne_float_literal`, `dynamic_type_tag_float_parse`,
`dynamic_type_tag_float_parse_fail`, `dynamic_type_float_tag_lhs_arith_unsupported`,
`dynamic_type_float_tag_rhs_arith_unsupported`, `dynamic_type_float_tag_int_arith`). Replacing the four tests with
`is_empty_type` (never matches) fails five of them: the two comparison tests flip verdict (`z == 1.5` on a tagged int is
wrongly reported successful), `dynamic_type_tag_float_parse` flips to failed, and the two refusal tests get a different
message. The `_fail` parse test and the int-arithmetic test are controls and pass either way. Of the 153 `dynamic_type_(scalar_tag|eq|branch|func|is)*` regression tests 137 pass; the 16
that do not were killed after more than 70 s, and `dynamic_type_branch_join_add` and `dynamic_type_eq_tagged_bound_fail` also
time out on master. Unit tests 1071/1071. Not run: Bitwuzla (not built here), the full python label, SV-COMP, coverage gate,
clang-format 23 (local is 18; the changed lines are clean under it).

## 228. The float-index guard and two storage tests read the IREP2 type (2026-12-20)

`python_list::raise_on_float_index` (the `TypeError` for a float list index or slice bound, #12349), the `elem_type.is_bool()`
arm of `is_numeric_storage` (`list_access.cpp`) and `declares_body_return_type` (`python_lambda.cpp`) tested the legacy type for
float, bool, signed and unsigned integers. They now probe `python_expr::scalar_probe_type` and test `is_floatbv_type`,
`is_bool_type`, `is_signedbv_type` and `is_unsignedbv_type`, as entries 193 to 227 do. Same type ids, except that `migrate_type`
maps a `c_enum` to `signedbv`; the Python frontend builds none. The pointer, struct and string tests stay on the legacy type.

Evidence, Z3 only: `--goto-functions-only` output of the 815 `regression/python` directories whose `main.py` contains `lambda`,
`eye` or `full`, or whose name contains `float`, `index` or `slice` is identical to master's, apart from timings, `__file__`,
`unpack`, `compvar` and temporary paths. Making the float-index test never match flips `irep2_list_float_index_fail` and
`irep2_list_float_slice_fail` to `VERIFICATION SUCCESSFUL`; `irep2_list_int_index` is the control. Making the
`declares_body_return_type` scalar tests never match fails `github_7745_int_return`; its bool arm and the `is_numeric_storage`
bool arm are pinned by the GOTO diff only. Unit tests 1071/1071; `check_python_tests.sh` passes. `list-slice-step-reverse`
needs Bitwuzla (not built here) and `dynamic_type_scalar_tag_list_slice_fail` does not finish in 250 s on master either. Not run:
Bitwuzla, the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18; the changed lines are clean under it).

## 229. The numpy dtype element tests read the IREP2 type (2026-12-21)

`numpy_dtype_of_element` (the kind of a numpy element type: bool, signed, unsigned, float) and `is_retyped_numpy_array`
(whether an array's leaf is a numeric numpy scalar) tested the legacy type with `is_bool`, `is_signedbv`, `is_unsignedbv` and
`is_floatbv`. Each now probes the type once with `scalar_probe_type` and tests the IREP2 kind, as entries 193 to 228 do. The
widths are still read from the legacy type. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python
frontend builds none. The complex test stays legacy (a struct tag). No new unsupported-construct path: a type matching no
kind still yields `nullopt` and is refused by the callers as before.

Evidence, Z3 only: unit tests 1071/1071; no new test was needed, existing ones pin both sites. Making both probes the empty type (never matches)
fails 18 of the first 123 of the 187 `regression/numpy/*(dtype|uint|int8|int16|float32|astype|invert|complex)` tests (for example
`advanced_dtype_integer_success`, `advanced_dtype_narrow_call_fail`, `elementwise_dtype_promotion_edge`); making only
`is_retyped_numpy_array`'s probe empty fails `advanced_dtype_view_success`. Unmutated, the first 1167 tests of `regression/numpy`
pass with none failing (the run was stopped there to stay inside the time cap). Not run: Bitwuzla (not built here), the rest of the numpy
label, the python label, SV-COMP, coverage gate, clang-format 23 (local is 18, which reflows unrelated lines; the changed lines
follow the surrounding style).

## 230. The lambda argument, bool-call and dunder scalar tests read the IREP2 type (2026-12-21)

Five more sites tested the legacy type: the argument types a lambda is specialised on (`signedbv`, `floatbv`, `bool`) in
`converter_funcall.cpp`, the bool test on a call's return type in the same file, the nondet type chosen after an unsupported
mixed-class arithmetic in `dunder_nondet_for_mixed` (`converter_dunder.cpp`), `dunder_result_truth`'s bool test, and the 64-bit
signed test in `converter_funcdef.cpp`. Each now probes with `scalar_probe_type` and tests the IREP2 kind, as entries 193 to 229
do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. Widths are still
read from the legacy type. The unsupported-construct refusal is unchanged.

Evidence, Z3 only: `--goto-functions-only` output of the 346 `regression/python` directories whose `main.py` contains `lambda`,
`__len__`, `__bool__`, `__eq__` or `__add__` is identical to the unchanged binary's, apart from timings, `__file__`, `unpack`,
`compvar` and temporary paths. Making the five tests never match changes the GOTO of 25 of them and fails six
(`github_5444_dictcomp_lambda_fail`, `github_5444_dictcomp_scope`, `github_8474_lambda{,_fail}`, `github_9126_lambda{,_fail}`), all
through the lambda argument test; the bool-call, dunder and funcdef tests are pinned by the GOTO diff only. Unit tests 1071/1071;
`check_python_tests.sh` passes; 345 of those 346 tests passed and none failed (the run was stopped at the 10-minute cap with one unfinished).
Not run: Bitwuzla (not built here), the full python label, SV-COMP, coverage gate, clang-format 23 (local is 18; the changed lines
follow the surrounding style).

## 231. The operator-mapping and tagged-literal float tests read the IREP2 type (2026-12-21)

`map_operator` (`converter_internal.h`) chose `lshr` for an unsigned right shift and the `ieee_*` operators for a float with
`type.is_unsignedbv()` and `type.is_floatbv()`; `dynamic_type_handler::build_addsub_literal` told a float literal from an int or
bool one with `literal.type().is_floatbv()`. Each now probes with `scalar_probe_type` and tests the IREP2 kind, as entries 193 to
230 do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. A literal that is
neither float, int nor bool is still refused with the same message.

Evidence, Z3 only: `--goto-functions-only` output of 500 `regression/python` directories (those whose `main.py` contains `>>`, a
float literal, `float`, `lambda`, `__add__` or `dynamic`) is identical to the unchanged binary's, apart from `__file__`,
`unpack` and `compvar` lines. Making `map_operator`'s probe the empty type changes the GOTO of `cmath_inverse_pure_imag_fail`
but no verdict, so that site is pinned by the GOTO diff only. Making the `build_addsub_literal` test never match makes the new
`dynamic_type_tag_float_literal_add` and `_fail` report the unsupported-literal error instead of a verdict;
`dynamic_type_tag_none_literal_add_unsupported` pins the refusal of a literal of another kind. Unit tests 1071/1071; `check_python_tests.sh` passes. Of the 151 `cmath`, `complex` and `dynamic_type_scalar_tag_(add|sub)` regression tests run
under `-j4`, six `complex_*` ones failed on this memory-limited machine (a worker was killed); two of them,
re-run alone, give no verdict with the unchanged binary either. Not run: Bitwuzla (not built here), the full python label,
SV-COMP, coverage gate, clang-format 23 (local is 18, which reflows unrelated lines; the changed lines follow the surrounding style).

## 232. The complex() and char-subtype scalar tests read the IREP2 type (2026-12-21)

Four sites in `function_call/builtins.cpp` tested the legacy type: the `__float__` result in `complex()` (floatbv), the
`__index__` result (signedbv, unsignedbv, bool), the unsigned-byte-array test that rejects a `bytes` argument, and
`is_char_subtype` (8-bit signed or unsigned). Each now probes with `scalar_probe_type` and tests the IREP2 kind, as entries 193
to 230 do. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. Widths are
still read from the legacy type. The `TypeError` and `NotImplementedError` refusals are unchanged. The fixedbv term in the
`min`/`max` operand check stays legacy: IREP2 has no `is_fixedbv_type`.

Evidence, Z3 only: `--goto-functions-only` output of the 136 `regression/python` directories whose `main.py` contains `complex(`
is identical to the unchanged binary's, apart from timings, `__file__`, `temp_` and temporary paths. Making the four probes the
empty type changes the GOTO of `complex_constructor_extended` and fails it (it pins the `__float__` and `__index__` results); the
byte-array and char-subtype sites are pinned by the GOTO diff only. The unmutated `complex_constructor_extended`, `complex_builtins`,
`complex_keyword_args`, `complex_string_parsing`, `complex_runtime_success_01..03` and `github_12387{,_fail}`, `github_9392{,_fail}`
tests pass; the first 78 of 144 `complex|cmath` tests pass serially and three heavy `complex_cmath_log*` ones timed out under load but
pass in 3.5 s alone with the same verdict as the unchanged binary. Not run: Bitwuzla (not built here), the unit tests and `check_python_tests.sh` (cut off at the time cap), the full python label, SV-COMP,
coverage gate, clang-format 23 (local is 18; the changed lines follow the surrounding style).

## 233. The bool-mask, view-hoist and update_symbol type tests read the IREP2 type (2026-12-21)

Three more legacy type tests now probe with `scalar_probe_type`: the bool element test in
`try_dispatch_bool_mask_variable_index` (`converter_expr.cpp`), the bool test on a Name operand in `freeze_numpy_view_operand`
(`converter_view_hoist.cpp`), and the signedness read in `update_symbol` (`converter_symbols.cpp`). Same type ids as the legacy
tests; the Python frontend builds no `c_enum`. Widths and the retyping of the symbol value stay legacy. Nothing unsupported is
newly accepted.

Evidence, Z3 only: `--goto-functions-only` output of the first 389 of the 836 `regression/numpy` directories whose name contains `mask`, `view`,
`where` or `compress` is identical to the unchanged binary's, apart from timings, `__file__`, `unpack`, `compvar` and temporary
paths. Making the three tests never match changes the GOTO of 28 of them (all `*mask*`) and fails all 28 with a conversion error,
so the mask test is pinned by regression tests; the view-hoist and `update_symbol` sites are pinned by the GOTO diff only (no
sampled test reaches them with a different result). Unit tests 1071/1071; `regression/numpy/.*mask` 36/36. Not run: Bitwuzla (not
built here), the full numpy and python labels (10-minute cap), SV-COMP, coverage gate, `check_python_tests.sh` (no test files
changed), clang-format 23 (local is 18, applied to the changed lines only).

## 234. The call-argument type tests read the IREP2 type (2026-12-22)

The scalar tests that decide how a Python call argument is passed (`function_call/expr.cpp`) tested the legacy type:
`coerce_tagged_argument` (floatbv), `refuse_float_to_int_argument`, `int_power_of_two_argument`, `real_to_complex_argument`,
`reject_list_for_numpy_parameter` and `reject_numpy_layout_mismatch`. Each now probes with `scalar_probe_type` and tests the IREP2
kind, as entries 193 to 233 do. The number test is a `type2tc` overload of `type_utils::is_number_type`, which replaces the
file-local `is_real_numeric_type` of `complex_handler.cpp`. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`;
the Python frontend builds none. The character-to-string argument test dropped its bitvector check: `char_type()`, which it is also
compared with, is always a bitvector. The comparisons with `char_type()` stay legacy. No refusal changed.

Evidence: `--goto-functions-only` output of 1008 `regression/python` and `regression/numpy` programs is identical to master's, apart
from timings, `__file__`, `unpack`, `compvar` and temporary paths. Making each of the nine probes the empty type (never matches), one
at a time, fails at least one test: `dynamic_type_scalar_tag_func_arg_float_unsupported`, `github_8222_float_int_param_fail`,
`github_10228`, and the new `irep2_call_arg_real_to_complex{,_fail}` (python), `irep2_call_arg_list_to_ndarray_unsupported` and
`irep2_call_arg_layout_mismatch_unsupported` (numpy); no test pinned the last two refusals before. The tests of these sites pass under
Bitwuzla and Z3, except `dynamic_type_scalar_tag_func_arg_concat_fail`, which gives no verdict in 170 s under Z3 on master either.
Unit tests
1082/1082. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build. Still legacy in the file: the builtin, `sum`/`min`/`max` and math-domain
tests (done in entry 236).

## 235. The string handler's format, conversion and membership type tests read the IREP2 type (2026-12-21)

The value-type tests left in `string/string_handler.cpp` now probe with `scalar_probe_type`: the format-spec dispatch
(`apply_format_specification`, `format_runtime_padding`, `format_runtime_value`), the bool and float arms of `str()`, `int()` and
`chr()`, the `int()` base test, the character test in `handle_string_membership`, the pointee test in
`handle_single_char_comparison`, and the bool default in `get_string_size`. No `is_bool`, `is_floatbv`, `is_signedbv` or
`is_unsignedbv` call remains in that file. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python
frontend builds none. Widths, `is_char_type` and the expression-id tests stay legacy. The refusals of `chr()` and `int()` are unchanged.

Evidence, Z3 only: `--goto-functions-only` output of 335 `regression/python` directories (format specs, `format`, `str`, `chr`,
`int` with a base, `in` on strings) is identical to the unchanged binary's, apart from timings, `__file__`, `unpack`, `compvar` and
temporary paths. Each of the 25 changed tests was then made never to match, one at a time. Existing tests' GOTO changes for 14 of
them; the new `irep2_scalar_to_str{,_fail}` fail for three more (runtime `str(bool)`, `str(float)` and decimal padding). For the
float-constant arm of `str()` and the membership test only the GOTO of a scratch program changed. No program tried pins the other six:
`get_string_size`, the bool arm of the format alignment, `int(bool)`, the two `int()` base tests and the pointee test. Of those 335
tests and the two new ones, 335 pass; `ir_ieee_str_big_int{,_fail}_cvc5` need CVC5 (not built here) and fail with the unchanged binary
too. Unit tests 1074/1074. Not run: Bitwuzla (its CaDiCaL download is blocked here), the full python label, SV-COMP, coverage gate,
clang-format 23 (local is 18, applied to the changed lines only).

## 236. The builtin, aggregate and math-domain type tests read the IREP2 type (2026-12-22)

The scalar tests entry 234 left in `function_call/expr.cpp` now read the IREP2 kind: `hash()`, `retype_or_typecast`, `str()` and
`float()` arguments, the constant fold of an overflowing constructor argument, `sort(reverse=)`, `astype(str)`, `int()` of a numpy
element, the constant folds of `sorted()` over tuples, `sum()` over a tuple, the element type that selects the `random`, `sum`, `min`,
`max`, `sorted` and `reversed` models, and the `log`, `sqrt` and `acos` domain guards, which test the migrated operand. No `is_bool`,
`is_floatbv`, `is_fixedbv`, `is_signedbv` or `is_unsignedbv` call on a type remains in that file. Same type ids, except that
`migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. Pointer, array, struct and string tests stay legacy. No
refusal changed.

Evidence: `--goto-functions-only` output of 1334 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs is identical
to master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary names. Each of the 24 probes was then given a wrong kind,
one at a time. Sixteen change a test's verdict. Three of those had no such test before: `float()` of an int name
(`irep2_float_of_int_to_str{,_fail}`), `astype(str)` of narrow integers (`irep2_astype_str_narrow_int_{success,fail}`) and the refusal of
`int()` of a uint64 element (`irep2_int_of_uint64_unsupported`). Six change only the GOTO program: `float()` of an expression
(`retype_or_typecast` adds the same cast), the two constant folds of tuple `sorted()` (the sorting network gives the same order), the
`reversed()` element test, and the `log` and `sqrt` guards. No program tried pins the `sort(reverse=)` and `acos` tests.

Unit tests 1082/1082. Of the 319 tests that are not KNOWNBUG and reach a changed probe, all pass under Bitwuzla and 310 under Z3; the
other nine fail or give no verdict in 90 s under Z3 on master too. Not run: the full python and numpy labels, SV-COMP, an instrumented
coverage build.

## 237. The numpy call handler's type tests read the IREP2 type (2026-12-22)

The scalar tests on a legacy type in `numpy/numpy_call_expr.cpp` now read the IREP2 kind through `scalar_probe_type`: the fill of
`full()` and `ones_like()`, the element type and the `where=`/`out=` casting rules of the arithmetic ufuncs, `reciprocal`, `fmod` and
`power`, the `transpose`, `dot`, `matmul` and element-wise model selection, and the host fold and range check of a scalar call with
`dtype=`. No `is_bool`, `is_floatbv`, `is_signedbv` or `is_unsignedbv` call on a type remains in that file. The
`type_utils::is_number_type(typet)` calls without another kind test beside them, the `char_type()` comparisons and the array and
pointer tests stay legacy, as do the widths in a dtype's name. No refusal or message changed.

Evidence: `--goto-functions-only` output of the 2745 `regression/numpy` tests and `regression/python` tests that use numpy was
compared with master's: 126 reach a changed probe and are identical, apart from timings, `__file__`, `unpack`, `compvar` and temporary
names; the others do not run the changed code. Each of the 23 probes was then made the empty type (never matches), one at a time.
Existing tests fail for eleven. The new `irep2_ones_like_float`, `irep2_dot_of_float_result` and `irep2_uint8_no_fold_range` pairs and
`irep2_ufunc_cast_message` fail for four more, and the `irep2_add_float_no_fold` pair when both operand probes of the element-wise model
selection are broken together. Eight are not pinned by a test of their own: those two operand probes taken singly and `may_hold_float`
of a literal change only the GOTO of a scratch program; `may_hold_float` of a name, the operator of `arithmetic_element` and the type of
a folded float change nothing in the programs tried; and the `transpose` of a name is reached only by programs that end in an
uncaught `symbolic_type_excp` on master too. No program tried reaches the `transpose` of a list literal.

Unit tests 1082/1082. Of the 126 existing tests that reach a changed probe, all pass under Bitwuzla and 125 under Z3; `fmod_symbolic`
exceeds the 100 s cap under Z3 and verifies in 291 s without it (277 s on master). Not run: the rest of the numpy and python labels, SV-COMP, an instrumented coverage build.

## 238. The assignment and store type tests read the IREP2 type (2026-12-22)

The scalar tests that decide how an assignment converts its value (`converter/converter_stmt.cpp`) tested the legacy type:
`is_scalar_retype`, `adjust_statement_types` and `convert_scalar_rhs`, `reject_attribute_scalar_change`, the member and `Any` stores
in `handle_assignment_type_adjustments`, `get_rhs_with_dict_resolution`, `widen_int_target_for_float_call`, the float rebind of a
tagged name, `fit_numpy_integer_store`, the dropped string store in `get_var_assign`, `store_compound_result` and
`get_compound_store`. Each now probes with `scalar_probe_type` and tests the IREP2 kind, as entries 193 to 236 do. Same type ids,
except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. No refusal changed. Pointer, array, struct
and string tests stay legacy, and so do the annotation, truthiness and conditional-expression tests of the file.

Evidence: `--goto-functions-only` output of 843 `regression/python` and `regression/numpy` programs is identical to master's, apart
from timings, `__file__`, `unpack`, `compvar` and temporary names. Each of the 21 probes was then given a wrong kind, one at a time.
Fourteen change a test's verdict. `github_8402` and `github_8381_attribute_int_to_float_refused` pin `is_scalar_retype` and the attribute
refusal; the new `irep2_assign_bool_to_number`, `irep2_assign_float_to_any`, `irep2_assign_float_to_int_branch` and
`irep2_assign_float_call_to_int_branch` (python), `irep2_store_casts_to_dtype` and `irep2_augassign_same_kind` (numpy), each a
SUCCESSFUL/FAILED pair, pin the rest. Three change only the GOTO program: the two division operands (a redundant cast) and the float
rebind of a tagged name. No program tried pins the other four: the any-pointer store into an int member, the dict-subscript target,
the dropped string store and the complex augmented assignment. An int array `+=` a float array is refused in `converter_binop.cpp`
before it reaches `get_compound_store`, so no test reaches that `TypeError`.

Unit tests 1083/1083. The 220 `regression/python` and `numpy` tests chosen for these constructs pass under Bitwuzla, and 219 pass under
Z3; `harness_cmath_abs` gives no verdict in 280 s under Z3 on master either. Not run: the full python and numpy labels, SV-COMP, an
instrumented coverage build.

## 239. The operand promotion tests of a binary operation read the IREP2 type (2026-12-22)

The scalar tests in `converter/converter_binop.cpp` that pair, promote and guard the operands of an arithmetic operation or a
comparison tested the legacy type: `int_float_pair`, `needs_operand_guard`, `coerce_erased_arith_operands`, the pointer coercions of
`get_binary_operator_expr`, `build_power`, `wrapped_result_type`, `build_arithmetic_binop`, `resolve_optional_operands`, the float
against string test, `int_float_comparison`, `read_unsigned_as_python_int` and `build_binary_expression`. Each now probes with
`scalar_probe_type` and tests the IREP2 kind, as entries 193 to 238 do. Same type ids, except that `migrate_type` maps a `c_enum` to
`signedbv`; the Python frontend builds none. No refusal changed. `build_binary_expression` also takes its widths from the probe, except
for a bool: `bool_type2t::get_width()` is 8, its storage, and the promotion needs 1, or a bool and an `int8` look equally wide. The `%`
format, and/or, chained comparison, class handle and numpy element-wise tests of the file stay legacy.

Evidence: of 1600 `regression/python` and `regression/numpy` programs, 1319 reach a changed probe, and their `--goto-functions-only`
output is identical to master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary names. Each of the 39 probes was then
made the empty type (never matches), one at a time, and the bool width 8.

Twenty-six of the probes and the bool width change a test's verdict. The new `irep2_binop_erased_int{,_fail}`,
`irep2_pow_float_exponent_overflow{,_fail}` (python) and `irep2_binop_bool_int8_{success,fail}` (numpy), and
`irep2_binop_float_erased_unsupported` for a refusal, pin six probes and the bool width, for which no test was found; existing tests pin
the rest (for example `casting7-fail` and `casting9-fail` for the refusal of a float ordered against a string). Three change only the GOTO
program: the bitwise operand cast and the two probes of the int/float reconciliation. No program tried pins the other ten: the pointee test
of a pointer compared with a number, the four operand tests of `int_float_comparison` (`build_binary_expression` adds the same cast),
the three result-type tests and the two tests of the last signed/unsigned cast.

Unit tests 1085/1085. Of 511 `regression/python` and `numpy` tests that reach a changed probe or pin one, all pass under Bitwuzla and 494
under Z3; the other 17 fail or give no verdict in 100 s under Z3 on master too, with identical GOTO output. Not run: the full python and
numpy labels, SV-COMP, an instrumented coverage build.

## 240. The remaining builtin type tests read the IREP2 type (2026-12-23)

The last scalar tests of `function_call/builtins.cpp` on a legacy type now read the IREP2 kind: the `abs()` overflow refusal, the string
tests of a name passed to `complex()`, the operand check and the common type of `min()`/`max()` with several arguments, and the element
truthiness of `any()`/`all()`. Integer widths come from the probe. Same type ids, except that `migrate_type` maps a `c_enum` to
`signedbv`; the Python frontend builds none. The test of `complex()` for an unsigned 8-bit element is removed: an earlier test has already
refused every such array. No refusal changed. Pointer, array and string tests stay legacy.

Evidence: `--goto-functions-only` output of the 799 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs that name one
of these builtins is identical to master's, apart from timings, temporary paths, `__file__` and `unpack` names; 136 of them reach a
changed test with a matching type. Each of the 14 tests was then made to never match, one at a time. Eleven change a test's verdict.
Existing tests pin `abs()` (`github_8892_abs_min_expr_unsupported`), the int/float pairs and the float operands (`github_3849_6-nondet`,
`github_10671_lambda_max_float`, `github_10486`). The new `irep2_minmax_bool_args{,_fail}`, `irep2_minmax_fixedbv{,_fail}` and
`irep2_any_number_truthiness{,_fail}` (python) and `irep2_minmax_mixed_width_{success,fail}` (numpy) pin the bool, fixed-point and integer
operands, the common width and the truthiness of an int and a float. No program tried pins the three tests of `complex()`: the unsigned
byte array is refused with the same error by the next test, a one-character name is refused either way, and `complex()` of an `int8` array
raises `ValueError` where CPython raises `TypeError`.

Two false proofs in this code, present before this entry, are kept and pinned as KNOWNBUG. `common_min_max_type` gives operands of
different integer types a signed type of the wider width, so `max(uint8(1), uint16(60000)) != 60000` verifies
(`numpy/minmax_unsigned_width_fail`). `compute_element_truthiness` has no fixed-point case, so under `--fixedbv` a float element is always
true (`python/all_float_fixedbv_fail`).

Unit tests 1085/1085. The 136 existing tests give their expected result under Bitwuzla, with a 100 s cap, except `cmath_utilities_core`,
which gives no verdict in 900 s on master either; under Z3 `np_linalg_eigvals_dense_3x3_success` needs more than the cap on a loaded
machine and passes without it. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 241. The conditional, truthiness and remaining assignment type tests read the IREP2 type (2026-12-22)

The scalar tests entry 238 left in `converter/converter_stmt.cpp` now read the IREP2 kind: the common type of a conditional expression's
arms (`resolve_ternary_type`), the bool tests of the truthiness helpers and of `if`, `while` and `assert` conditions, the refusal of an
int arm in a float lambda, the check of a float returned from a function annotated `-> int`, the result type of a lambda call and of an
array operation, `tolist()`, the scalar read of a view parameter, the element type of a sorted list literal, the two tests of a one-character
`str` before `+=`, the string-literal store and the pointee test of an annotation. The bool tests share `has_bool_type`.
`string_literal_address` decodes its characters with `constant_int_value`. No `is_bool`, `is_floatbv`, `is_signedbv`, `is_unsignedbv` or
`type_utils::is_integer_type` call on a type remains in that file. Same type ids, except that `migrate_type` maps a `c_enum` to
`signedbv`; the Python frontend builds none. No refusal changed. Pointer, array, struct and string tests stay legacy.

Evidence: `--goto-functions-only` output of 2000 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs is identical to
master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary names. Each of the 28 probes was then given a wrong answer, one
at a time: the empty type, or true and false for a bool test. Nineteen change a test's verdict. The new `irep2_ifexp_int_float_arms{,_fail}`,
`irep2_char_str_augassign{,_fail}` and `irep2_lambda_result_type{,_fail}` (python), and `irep2_ifexp_mixed_sign_arms_{success,fail}` and
`irep2_tolist_float32_{success,fail}` (numpy) pin six of them; existing tests pin the rest (for example `github_1966_fail` for the
`-> int` check). The bool test of an `if` value in `apply_bool_dunder` changes only the GOTO program. No program tried pins the other
eight: the annotation pointee test, the element of `(a * 2)[1]`, the sorted list literal, the string-literal store, the two tests of
`bound_value_truthiness`, the `if` value test of `apply_string_truthiness` and the bool result of a truth dunder.

Unit tests 1085/1085. Of the 284 sampled tests that reach one of the less common probes, all pass under Bitwuzla except `humaneval_117`, a
FUTURE test, and 280 pass under Z3; the other three (`github_10672_lambda_split_zero_div_fail`, `humaneval_17`, `list_copy_slot_rebind`)
give no verdict in 100 s under Z3 on master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 242. The numpy element-wise type tests read the IREP2 type (2026-12-22)

The scalar tests of the element-wise operators in `converter/converter_binop.cpp`, which entry 239 left legacy, now probe with
`scalar_probe_type` and test the IREP2 kind: `is_numeric_scalar_type`, `is_char_element`, the float test of `numpy_element_op`, the
narrow-integer test of `numpy_elementwise`, `cast_weak_float_compare`, the result test of `numpy_array_arithmetic`, `is_numpy_uint64`,
the two-bool-arrays refusal, the rank of `reject_unsafe_in_place_cast`, and the numeric test of `handle_array_operations`. Same type ids,
except that `migrate_type` maps a `c_enum` to `signedbv`; the Python frontend builds none. Integer widths come from the probe. No refusal
changed. A second float test in `numpy_element_op` could not be reached, as a float `%` or `//` has already returned, and is removed.
`operand_shape` tests for an array first, so an array type is not migrated to learn that it is no scalar. The `%` format, and/or, chained
comparison, class handle, tuple, string-operand and list-addend tests of the file stay legacy.

Evidence: `--goto-functions-only` output of 993 `regression/numpy` and `regression/python` programs is identical to master's, apart from
timings, `__file__`, `unpack`, `compvar` and temporary names; 836 of them reach a changed probe. Each of the 12 probes was then made the
empty type (never matches), one at a time. Eleven change a test's verdict. Existing tests pin nine (for example `array_floordiv_success`,
`int8_mod_floordiv`, `advanced_dtype_uint64_mix_fail`), the two operands of the float32 comparison only through one assertion of
`advanced_dtype_complex_success`; `irep2_weak_float_compare_{success,fail}` now test it directly. No test was found for the other two:
the new `irep2_str_plus_array_unsupported` pins the character test, and `irep2_inplace_*_array_unsupported` the in-place rank, without
which `uint8_array += int8_array` was accepted and verified. `irep2_inplace_unsigned_array_success` fails when only
the signed rank is broken. No program tried pins the numeric test of `handle_array_operations`: the four programs that reach it add
strings, and breaking it leaves the GOTO program of `github_4668_string` unchanged.

Unit tests 1085/1085. Of 233 existing tests that reach a changed probe, all pass under Bitwuzla and 229 under Z3 with a 100 s cap: three
fail or give no verdict on master too, and `sklearn_logistic_robust_fail` exceeded the cap under load but gives its verdict in 66 s
(62 s on master). The GOTO output of all four is identical to master's. The seven new tests pass under both. Not run: the full python and
numpy labels, SV-COMP, an instrumented coverage build.

## 243. The remaining binary-operation type tests read the IREP2 type (2026-12-23)

The scalar tests entries 239 and 242 left in `converter/converter_binop.cpp` now read the IREP2 kind: the operand tests of `%d`, `%s` and
`%f` formatting, the float test of `guard_nonfinite_float_to_int`, the bool and float tests of and/or, the integer test of a chained
comparison, the constant test of `keep_operand_calls`, the object-handle test, the float test of a string ordering, the number tests of
tuple comparison, and the operand tests of a tuple or list plus a number. No `is_bool`, `is_floatbv`, `is_signedbv` or `is_unsignedbv`
call on a type remains in that file. `has_bool_type` moves from `converter_stmt.cpp` to `converter_internal.h`, and one
`has_number_kind` replaces three copies of a lambda. Same type ids, except that `migrate_type` maps a `c_enum` to `signedbv`; the Python
frontend builds none. No refusal changed. Pointer, array, struct and string tests stay legacy.

Evidence: `--goto-functions-only` output of 1525 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs is identical to
master's, apart from timings, `__file__`, `unpack`, `compvar` and temporary names; 1217 of them reach a changed test and 496 with a
matching type. Each of the 20 tests was then made to never match, one at a time. Seventeen change a test's verdict. Existing tests pin
thirteen (for example `github_8224` for `%s`, `tuple_ordering` for tuple order, `github_4796_object_handle_eq` for the handle). The new
`irep2_chained_compare_any{,_fail}`, `irep2_tuple_eq_int_float{,_fail}`, `irep2_concat_number_type_error{,_fail}` and
`irep2_boolop_bool_or_instance_unsupported` pin the other four. The bool test in `emit_guarded_boolop` changes only the GOTO program (a
redundant cast). No program tried pins the one in `guard_boolop_operands`. No program tried gives the result-type test of a
value-producing and/or a bool; made to always match, it breaks `boolop_instance_bool`.

Unit tests 1085/1085. Of the 485 CORE and THOROUGH tests that reach a changed test with a matching type, the new ones included, all pass
under Bitwuzla or the solver and mode their flags name, and 468 under Z3; the other 17 give no verdict in 60 s under Z3 on master either.
Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 244. The container and bytes-literal type tests read the IREP2 type (2026-12-23)

The scalar tests on a legacy type in the list, dict and tuple handlers now read the IREP2 kind through
`scalar_probe_type`: the int value and float default of `get`/`pop`/`setdefault` (`result_type_with_default`), the element width of a
slice store, the pointee of an indexed `bytes` parameter, the asserts of `list_repetition`, and the int members of
`is_coercible_member`. So do the element test of `is_bytes_literal` and the two tests of `reject_bool_to_int_retype`, which postdates
entry 241. `type_utils::is_integer_type` lost its last caller and is removed. Same type ids, except that `migrate_type` maps a `c_enum`
to `signedbv`; the Python frontend builds none. No refusal changed. Pointer, array, struct and string tests stay legacy, and so do
`is_char_type`, `is_float_vs_char`, `is_numpy_scalar_type` and the legacy `is_number_type` of `type_utils.h`, and the bool test of
`promote_to_complex`.

Evidence: `--goto-functions-only` output of 2202 `regression/python` and `regression/numpy` programs, chosen by a grep for these
constructs, is identical to master's, apart from timings, temporary paths, `__file__`, `unpack`, `compvar` and temporary names; 1071
of them reach a changed test. Each of the eight tests was then made to never match, one at a time. Six change a test's verdict:
`github_12704{,_fail}` pin the two dict tests, `bytes_param_subscript` the `bytes` parameter,
`bool_arithmetic_branch_retype_fail` the two bool rebind tests, and the new `irep2_tuple_member_width{,_fail}` the tuple members. The
other two are not pinned. Without the slice element width the model reads each element's own size, so no verdict changes; the new
`irep2_slice_store_width` fails when the width is halved, but its `_fail` counterpart fails either way. No program tried gives
`is_bytes_literal` an unsigned element. The asserts are compiled out of a RelWithDebInfo build and were not exercised.

Unit tests 1085/1085. The 57 existing tests that reach a changed test with a matching type, and the four new ones, pass under Bitwuzla
or the solver their flags name, and under Z3. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 245. The shared scalar predicates of type_utils read the IREP2 type (2026-12-23)

The scalar predicates entry 244 left legacy now read the IREP2 kind: `is_char_type`, `is_float_vs_char`, `is_number_type`,
`is_numpy_numeric_element` and `is_numpy_scalar_type` of `type_utils.h`, and the bool test of `promote_to_complex`. The
`#cpp_type` tag is read from the IREP2 integer (`integer_spelling`). Their `typet` overloads stay, for callers that hold a
legacy type, and delegate. `is_complex64_type` and the pointer, array, struct and string tests stay legacy. No refusal changed.

These predicates are asked about any type, not only scalars, and `migrate_type` dereferences null on an array whose size is
nil. `scalar_kind` therefore answers the empty type for an array, pointer, struct or function without migrating it.

Evidence: an instrumented build compared the old and new answer at each call over 1138 `regression/python` and
`regression/numpy` programs, chosen by a grep for these constructs; 1125 reach a predicate and none disagrees. Their
`--goto-functions-only` output is identical to master's, apart from timings, temporary paths, `__file__` and `unpack` names.
Both runs used a first version of `scalar_kind`, which skipped only arrays of unknown size and pointers to them; the final
one gives identical output on a random 300 of the programs. Each predicate was then made to never match, one at a time.
Existing tests change verdict for all but two (for example `github_7552_len` for the character test, `int8_mod_floordiv` for
the numpy scalars). The new `irep2_char_vs_float{,_fail}` pin the character test in a comparison with a float. No program
tried makes `is_float_vs_char` true, and none changes verdict without the bool test of `promote_to_complex`; the unit tests
in `irep2_type_roundtrip_test.cpp` and `complex_type_test.cpp` pin both. The first also passes with master's headers.

Unit tests 1086/1086. The 393 of those programs' tests in which a predicate matches, and the two new ones, pass under Bitwuzla
or the solver their flags name. Under Z3 378 pass; the other 17 give no verdict within 60 s or run out of memory, on master
too. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 246. The void pointer test reads the IREP2 type (2026-12-23)

A value whose Python type is lost is held as a `void *`. The test for it, a pointer whose pointee id is `empty`, was written out at 23
places on the legacy type. They now share `python_expr::is_void_pointer`, which reads the IREP2 type. `migrate_type` reads a pointee with
no type as the empty type, and crashes on an array without a size, so the helper answers those, and the other aggregate pointees, without
migrating them. A pointee of `constructor`, `destructor`, `ellipsis` or `ptrmem` would also migrate to the empty type; the frontend builds
no such pointer. No refusal changed. Still legacy: `may_hold_class`, which also accepts an array of empty, `unpack_unresolved`, which
follows the pointee first, and the comparisons with `any_type()`.

Evidence: an instrumented build compared the old and new answer at each call over 2571 `regression/python` and `regression/numpy`
programs, a sample of those a grep for these constructs selects; 2321 ask the question, 235 get a true answer, and none disagrees. Their
`--goto-functions-only` output is identical to master's, apart from timings, temporary paths, `__file__`, `unpack`, `compvar` and
temporary names. Each call was then made to answer false, one at a time. Existing tests change verdict for twelve (for example
`github_12308` for a tuple member, `type_eq_erased_type` for `type(x) == int`). The new `irep2_any_attribute_eq_str{,_fail}`,
`irep2_concat_any_attribute{,_fail}` and `irep2_dict_untyped_key_unsupported` pin three more. Four change only the GOTO program: the
ordering of two lost types, the `char *` cast of a `strcmp` operand, `is_cell_type`, and the divisor of `divmod`. The rest are not
pinned: `get_python_type_category`, the right operand of a comparison with a string, `retype_placeholder_to_class`, the store into an int
member and the string mismatch test show no effect in the programs tried. Breaking the tuple rebind test makes a scratch program
verify that is a false alarm on master. No caller enables the branch in `char_utils.cpp`.

Unit tests 1086/1086. Of the 235 tests with a true answer, seven are KNOWNBUG and unchanged; the other 228 pass under Bitwuzla or the
solver their flags name, and 225 under Z3. The other three give no verdict in 150 s under Z3 on master either. The five new tests pass
under both. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 247. The character type tests read the IREP2 type (2026-12-23)

A `str` is a char array or a `char *`, and 51 places in the Python frontend recognised its element by comparing a legacy type with
`char_type()`. They now share `type_utils::is_char_integer`, which reads the IREP2 type. `is_char_storage`, the same test without the
elements `numpy_integer_type` tags, and `is_fixed_width_unsigned` read it too, and so do the callers that go through them: both
`is_string_type` and `is_numpy_string_array`. The comparison ignored the tag, so the 51 places use `is_char_integer` and still accept a
NumPy `int8`. `scalar_kind` also answers a union without migrating it. No refusal changed. An 8-bit C bitfield would now read as a char;
no operational model declares one. Still legacy: the array and pointer tests around these, and `is_complex64_type`.

Evidence: `--goto-functions-only` output of 1113 `regression/python` and `regression/numpy` programs, half chosen by name and half at
random from those a grep for these constructs selects, is identical to master's, apart from timings, temporary paths, `__file__`,
`unpack` and `compvar` names. The build compared the old and new answer at each call; over those and 202 more programs none disagrees.

Each of the 51 places was then made to answer false, one at a time, in up to 26 of the tests where it answers true. Existing tests change
verdict for 19. The new `irep2_dict_popitem_str{,_fail}`, `irep2_char_argument_str{,_fail}`, `irep2_list_append_char{,_fail}`,
`irep2_char_ifexp_str{,_fail}`, `irep2_list_for_str_parameter{,_fail}` and `irep2_ufunc_out_str_array_unsupported` pin six more, and
`irep2_str_of_str{,_fail}` pin `convert_to_string` again. Twelve change only the GOTO program: the string default of `dict.get`, the
interned tag of a dynamic value, a pointer and a character in the element type registry, `strlen` of a `char *`, `ord` of a folded
string, `len` of a constant, format padding, the folds of `replace`, `find` and a tuple of affixes, and the operand name of a `complex`
error. Nine answer true without effect: `complex()` of a character, both tests of `char_as_string`, the number-to-string rebind, two in
`dict.pop`, two in the registry, and `ensure_null_terminated_string`. Five never answer true in the programs tried: an array result of
`setdefault`, the linear algebra entries, a constant without operands, and the two that keep a `str` out of the `bytes` folds.
`is_fixed_width_unsigned` is pinned by `uint64_above_int64_max{,_fail}`, and a unit test covers all three predicates.

Unit tests 1088/1088. Of the 778 tests in which a changed predicate answers true, seven are KNOWNBUG or FUTURE; the other 771, the new
ones included, pass under Bitwuzla or the solver their flags name, and 762 under Z3. The other nine give no verdict in 120 s under Z3 on
master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 248. The comparisons with a scalar type read the IREP2 type (2026-12-23)

The Python frontend compared a legacy type with `bool_type()`, `double_type()`, `long_long_int_type()`, `int_type()`, `size_type()` and
their like in 44 places. They now compare `scalar_kind` with the `*_type2()` of the same type: `type_to_string`, `int_storage_type`,
`is_optional_scalar`, `is_bytes_value`, a nested `Literal`, the tagged-scalar payload, the element tests of the list handlers, and the
tests that skip a cast to a type the value already has. A comparison ignores `#cpp_type` on both sides, as before. No refusal changed.
Still legacy: the comparisons through a local variable (such as `int_type` in `converter_expr.cpp`), and those with `none_type()`,
`any_type()` and the list type. Entry 247 is the character type tests (#13122).

Evidence: an instrumented build compared the old and new answer at each call over 1521 `regression/python`, `numpy`, `humaneval` and
`python-intensive` programs, a sample of those a grep for these constructs selects; none disagrees. Their `--goto-functions-only` output
is identical to master's, apart from timings, temporary paths, `__file__`, `unpack`, `compvar` and temporary names. Each call was then
made to answer false, one at a time. Existing tests change verdict for fourteen (for example `github_10970` for an int element,
`github_2978_9` for `Literal`, `github_12713` for `bytes`). The new `irep2_float_param_in_list{,_fail}` pin the float test of a number
lookup, and a unit test pins thirteen, ten of them nothing else does. Eighteen are not pinned. Twelve only choose whether to cast. Five
choose a shorter path to the same answer: the float test of `__float__`, the int and float payload copies, and the two bool tests of
list equality. The sample never reaches the bool pointee test of a constant compared with `None`. The new
`irep2_bytes_param_isspace{,_fail}` pin `bytes.isspace()` on a parameter.

Unit tests 1088/1088. Of 502 tests that reach one of the less common comparisons with a matching type, the four new ones included, ten
are KNOWNBUG or FUTURE and still fail. Under Bitwuzla or the solver their flags name the other 492 pass except
`cmath_intermediate_advanced`, which gives no verdict in 600 s on master either. Under Z3 469 pass and 23 give no verdict in 100 s; on
master the same tests time out, except `np_linalg_runtime_argument_once_edge`, which takes 81 s there and 90 s here with an identical
GOTO program. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 249. The comparisons with `any_type()` read the IREP2 type (2026-12-24)

Entries 246 and 248 left the comparisons with `any_type()`, the `void *` of a value whose Python type is lost. All 40 now ask
`python_expr::is_void_pointer`: 35 compared a legacy type, one of them with `pointer_typet(empty_typet())`, and five migrated both sides
and compared those. The IREP2 overload now answers a nil type, as those five did. No refusal changed. Still legacy: the comparisons with `none_type()` and with the list type.

Evidence: an instrumented build compared the old and new answer at each call over 2234 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, partly a sample and partly chosen for these constructs; none of 215035 calls
disagrees. The `--goto-functions-only` output of 1200 of them is identical to master's, apart from timings, temporary paths, `__file__`,
`unpack`, `compvar` and temporary names.

Each call was then made to answer false, one at a time. Existing tests change verdict for sixteen (for example `github_8913` for the key of
an erased element, `github_7876` for an opaque parameter, `repr_untyped_param` for `repr`). New tests pin eleven more:
`irep2_concat_untyped_number{,_fail}` (both operands), `irep2_dynamic_arg_untyped_param{,_fail}`, `irep2_none_attribute_to_list{,_fail}`,
`irep2_ifexp_any_str`, `irep2_any_rebound_both_arms{,_fail}`, `irep2_set_of_attribute_list{,_fail}`, `irep2_any_none_in_str_list{,_fail}`,
`irep2_rmul_any_param{,_fail}`, `irep2_boolop_any_operand_unsupported` and `irep2_untyped_receiver_method_unsupported`.
`irep2_ifexp_any_str_fail` fails either way.

Thirteen are not pinned. Eleven answer true without a verdict changing in the programs tried: `tag_none_flagged_attributes`,
`refine_any_param_to_list`, `refine_any_param_from_elements`, `reject_if_symbolic_shape_param`, `upgrade_param_type_from_default`, the
store of a bool into an any-typed member, `resolve_any_subscript_array_type`, `resolve_numpy_arithmetic_type`, both tests in
`get_var_assign`, and `joins_divergent_kinds`. The test in `declare_tag_for_binop_result` was only seen to answer false, and no program
reached the one in `resolve_numpy_reducer_call_array_type`.

Unit tests 1089/1089. Of 239 tests that reach one of the less common comparisons with a matching type, the new ones included, four are
KNOWNBUG and still fail; the other 235 pass under Bitwuzla or the solver their flags name, and 234 under Z3. `tagged_attr_store_fail`
gives no verdict in 200 s under Z3 on master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 250. The comparisons with `none_type()` read the IREP2 type (2026-12-24)

Entry 249 is the comparisons with `any_type()` (#13168). `None` is held as a `bool *`, and 54 places in the Python frontend compared a
legacy type with `none_type()`, two of them through a variable. 52 now share `type_utils::is_none_type`, which reads the IREP2 kind of the
pointee; two tests that spelled out the same question use it too. The other two are removed, as an earlier branch had already taken every
pointer that reaches them: `build_none_check` and the `None` read of `dict.setdefault`. No refusal changed. Still legacy: the comparisons
with the list type, and `returns_no_value` in `util/lang/python_types.cpp`.

Evidence: an instrumented build compared the old and new answer at each call over 2400 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, a sample of those a grep for these constructs selects; none disagrees. Their
`--goto-functions-only` output is identical to master's, apart from timings, temporary paths, `__file__`, `unpack`, `compvar` and
temporary names.

Each of the 54 calls was then made to answer false, one at a time, in up to 12 of the tests where it answers true. Existing tests change
verdict for 25 (for example `list_none_slot_ctor` for a constructor stored into a `None` slot, `github_8764_type_none` for `type(None)`).
The new `irep2_none_divmod{,_fail}`, `irep2_none_container{,_fail}`, `irep2_none_beside_nested_list{,_fail}`,
`irep2_none_slice_bound{,_fail}`, `irep2_none_implicit_return{,_fail}`, `irep2_none_element_rebound{,_fail}` and
`irep2_none_from_call{,_fail}` pin nine more, and a unit test covers the predicate.

Twenty are not pinned. Fourteen answer true without a test changing its verdict: `compute_element_truthiness`, `may_hold_none`, the
left operand in both tests of `handle_none_check_setup`, `retype_placeholder_to_class`, the message of `not_callable_function`,
`convert_scalar_rhs`, a `None` element read and the payload cast in `list_access.cpp`, `build_type_assertion`, the `None` value of
`dict.get`, both tests of `dict.setdefault`, and the default of `dict.pop`. Six were not seen to answer true: the constant test of
`handle_none_comparison`, both operands of the explicit default of `dict.get`, a `None` in a `Literal`, a bare `return`, and the receiver
test of `bind_call_receiver`.

Unit tests 1090/1090. Of the 676 tests that reach a comparison other than the missing-return one with a matching type, the new ones
included, nine are KNOWNBUG and still fail. Of the other 667, 662 pass under Bitwuzla or the solver their flags name, and 659 under Z3.
The rest give no verdict in time or, for four `--ir-ieee --z3` tests, fail under Z3 4.8.12; each does the same on master. Not run: the
full python and numpy labels, SV-COMP, an instrumented coverage build.

## 251. The list type tests of the container handlers read the IREP2 type (2026-12-24)

Entries 249 and 250 are the comparisons with `any_type()` (#13168) and `none_type()` (#13176). A list is held as a pointer to the
model's `__ESBMC_PyListObj`, and the list, dict and set handlers (`python-list/`, `python-dict/`, `set/`) compared a legacy type with
`get_list_type()`. Their 45 comparisons now share `type_handler::is_list_type`, which reads the symbol name from the IREP2 pointee. One
more is removed: `handle_range_slice` asked it of an array, which is never a list. No refusal changed. Still legacy: about a hundred
comparisons in `converter/`, `function_call/`, `string/`, `numpy/` and `lambda/`, some of which follow the pointee first.

Evidence: an instrumented build compared the old and new answer at each call over 1800 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, a random sample of the 7617 a grep for these constructs selects; 1157 ask the question,
509 get a true answer, and none disagrees. Their `--goto-functions-only` output is identical to master's, apart from timings, temporary
paths, `__file__`, `unpack` and `compvar` names.

Each of the 45 calls was then made to answer false, one at a time, in up to 14 of the tests where it answers true. Existing tests change
verdict for 17 (for example `github_8472_shapes_unsupported` for a list that mixes element types, `set_union` for the set operands). The
new `irep2_list_literal_repetition{,_fail}`, `irep2_list_attribute_depth{,_fail}`, `irep2_list_eq_nested_float{,_fail}`,
`irep2_dict_list_of_tuples{,_fail}` and `irep2_dictcomp_over_call{,_fail}` pin ten more, and `irep2_list_float_index` with the existing
`irep2_list_float_index_fail` pins one. A unit test covers the predicate.

Seventeen are not pinned. Six answer true without a test changing its verdict: both operands of `require_stored_types`, `kind_of`,
`store_replaces_element`, the left operand of `repeat_variable_list`, and the result of `dict.setdefault`. Eleven were not seen to answer
true: a pointer to a list in a slice store, the five of `handle_comprehension`, the "other operand" tests and the two symbol lookups of
`list_repetition`, and the call operand of a set operation.

Unit tests 1090/1090. Of the 509 tests with a true answer, eight are KNOWNBUG or FUTURE and still fail. Of the other 501, 500 pass under
Bitwuzla or the solver their flags name, and 494 under Z3. The rest give no verdict in 60 s, on master either. The new tests pass under
both. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 252. The list type tests of the statement converter read the IREP2 type (2026-12-24)

Entry 251 moved the container handlers to `type_handler::is_list_type`. The 24 comparisons with `get_list_type()` in
`converter/converter_stmt.cpp` now use it too, and `first_list_arg_id` and `copy_list_literal_elem_types` no longer take the list type as a
parameter. No refusal changed. Still legacy: the comparisons in the rest of `converter/` (`converter_binop.cpp` holds most of them),
`function_call/`, `string/`, `numpy/`, `math/` and `lambda/`.

Evidence: an instrumented build compared the old and new answer at each call over 1139 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, 600 of them a random sample and the rest chosen by a grep for these constructs or by
test name; 1107 ask the question, 484 get a true answer, and none disagrees. Their `--goto-functions-only` output is identical to
master's, apart from timings, temporary paths, `unpack` and `compvar` names.

Each of the 24 calls was then made to answer false, one at a time, in up to 14 of the tests where it answers true. Existing tests change
verdict for 17 (for example `del_list_element` for `del a[i]`, `dict44_fail` for `assert` of a list, `number_to_list_rebind_branch_refused`
for the refusal of a number rebound to a list in a branch). The new `irep2_list_name_to_str_unsupported`, `irep2_list_from_untyped_dict{,_fail}`
and `irep2_nested_unpack_tuple_param{,_fail}` pin four more: a string stored into a list name, the first of the two target tests in
`get_rhs_with_dict_resolution`, `record_param_tuple_member` and `hold_param_tuple_member_list`. A list rebound to a str is refused
since #13324.

Three are not pinned. Two answer true without a test changing its verdict: the list target of an untyped value in
`handle_assignment_type_adjustments`, and the second target test in `get_rhs_with_dict_resolution`. The pointer to a list in an `assert`
was not seen to answer true.

Unit tests 1092/1092. Of the 490 tests with a true answer, the new ones included, three are KNOWNBUG and still fail. The other 487 pass
under Bitwuzla or the solver their flags name, and 481 under Z3; the remaining six give no verdict in 60 s, on master either. Not run:
the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 253. The list type tests of the operators and subscripts read the IREP2 type (2026-12-24)

Entries 251 and 252 are the container handlers and `converter_stmt.cpp`. The 38 comparisons with `get_list_type()` in `converter_binop.cpp` and
`converter_expr.cpp` now go through `type_handler::is_list_type`: 35 call it, two were a copy of `is_list_value` and call that, and one is
removed, as a chained subscript had already accepted every pointer. Ten functions lose the `list_type` parameter they only compared
with. No refusal changed. Still legacy: about fifty comparisons in the other files of `converter/`, `function_call/`, `string/`, `numpy/`,
`math/` and `lambda/`, and the two comparisons with the list struct itself in `is_python_list_model_type`.

Evidence: an instrumented build compared the old and new answer at each call over 1368 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, drawn from those a grep for these constructs selects; 603 get a true answer and none
disagrees. Their `--goto-functions-only` output is identical to master's, apart from timings, temporary paths, `__file__`, `unpack`,
`compvar` and one temporary named after an address.

Each of the 35 calls was then made to answer false, one at a time. The new `irep2_list_*` tests pin 18: `percent_repr`, `or_none`,
`other_kind`, `none_container`, `holds_none`, `repeat_variable`, `add_non_list`, `fancy_index` and `boolop_identity`, each with a `_fail`
half, and the refusals `boolop_empty_unsupported`, `boolop_bool_unsupported`, `boolop_return_unsupported` and
`times_list_unsupported`. Existing tests pin three more: the operand of a tuple concatenation (`github_9088`) and both operands of a list
concatenation.

Fourteen are not pinned. Six answer true without one of up to 25 tests changing its verdict: both operands of a set operation, the call
operand of `resolve_list_call`, the cast of an untyped right operand of `+`, the first test of `is_python_list_model_type` and the first
test of `subscript_targets_list_model`. Six were not seen to answer true: the pointer to a list in `boolop_operand_may_be_empty`,
`is_list_value`, `is_python_list_model_type` and `subscript_targets_list_model`, and both tests of `is_list_model_type`. The last two, in
`coerce_erased_arith_operands`, answer true for `[1] / 2.0` and `1.5 - [1]` held in variables. CPython raises a TypeError there and ESBMC
reports success, before this change and after it; that is a separate defect, and no test pins the wrong answer.

Two of the calls were not evaluated by any program of the sample: the second float test of `coerce_erased_arith_operands` and the pointee
test of `is_list_model_type`.

Unit tests 1093/1093. Of the 603 tests with a true answer, 19 are KNOWNBUG or FUTURE and still fail. The other 584 pass under Bitwuzla or
the solver their flags name, `github_11484` needing more than 60 s, and 572 under Z3; ten of the remaining 12 give no verdict in 60 s, on
master either, and two take 66 s on both. The new tests pass under both. The Z3 run of the 584 and the GOTO comparison predate the merge
of entry 252. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 254. The list type tests of the function converter read the IREP2 type (2026-12-24)

Entries 251 to 253 moved the container handlers, the statement converter and the operators to `type_handler::is_list_type`. The 16
comparisons with `get_list_type()` in `converter_funcall.cpp`, `converter_funcdef.cpp` and `converter_types.cpp` now use it too. No
refusal changed. The call, string, math, numpy and lambda handlers are entry 254 (#13261). Still legacy after both: `tuple(x)` in
`function_call/expr.cpp`, which follows the pointee first, and the two comparisons with the list struct itself in
`is_python_list_model_type`.

Evidence: an instrumented build compared the old and new answer at each call over 959 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, a sample of those a grep for these constructs selects; 820 ask the question, 616 get a
true answer, and none disagrees. Their `--goto-functions-only` output is identical to master's, apart from timings, temporary paths,
`__file__`, `unpack` and `compvar` names.

Each of the 16 calls was then made to answer false, one at a time, and each changes the result of a test. Existing tests pin eight (for
example `list_ctor_copies` for the argument of `list(x)`, `typed_list_none_return` for a list return that may be `None`). The new
`irep2_list_copy_of_call{,_fail}` pin the list a call returns, `irep2_list_or_none_param{,_fail}` a quoted `"list | None"`,
`irep2_list_param_nested_position{,_fail}` a list of lists at one position of an argument, `irep2_list_kwonly_default{,_fail}` a
keyword-only default, and `irep2_list_annotated_array_param{,_fail}` and `irep2_list_annotated_view_param{,_fail}` a numpy array and a
view passed to a parameter annotated `list`. `irep2_list_param_str_and_list_unsupported` and `irep2_list_annotated_symbolic_shape_fail`
pin two refusals. `irep2_list_param_nested_mixed_unsupported` pins the refusal of a nested list without one element type, which was
accepted when its comparison answered false.

Unit tests 1093/1093. Of the 616 tests with a true answer and the 15 new ones, four are KNOWNBUG and still fail. The other 627 pass under
Bitwuzla or the solver their flags name, two of them needing more than 60 s, on master too, and 612 under Z3. Of the remaining 15, 14 give
no verdict in 60 s on master either, and `np_linalg_symbolic_det_2x2_success` takes 45 to 62 s on both, with identical verification
conditions. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 255. The list type tests of the call handlers read the IREP2 type (2026-12-24)

Entry 251 introduced `type_handler::is_list_type`; entry 253 is the operator and subscript code (#13239). The 27 comparisons with
`get_list_type()` in `function_call/`, `string/`, `math/`, `numpy/` and `lambda/` now use it too. `is_list_typed` is removed: its second
arm asked for a type that is both a pointer and a symbol, so it never held. No refusal changed. Still legacy: `tuple(x)` in
`function_call/expr.cpp`, which follows the pointee first, and the comparisons in `converter_funcall.cpp`, `converter_funcdef.cpp` and
`converter_types.cpp`.

Evidence: an instrumented build compared the old and new answer at each call over 2851 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, those a grep for these constructs selects; 1639 ask the question, 603 get a true
answer, and none disagrees. Their `--goto-functions-only` output is identical to master's, apart from timings, temporary paths,
`__file__`, `unpack` and `compvar` names.

Each of the 27 calls was then made to answer false, one at a time. Existing tests change verdict for 19 (for example
`set_literal_receiver_relations_fail` for a set literal receiver, `github_9766_object` for an element of a nested list,
`github_7328_list_elem` for a lambda argument). The new `irep2_class_list_append_str{,_fail}` pin a list held as a class attribute, and
`irep2_list_attribute_unknown_method{,_fail}` a call of a method that `list` does not have.

Six are not pinned. Two answer true without a test changing its verdict: the element types recorded for a list argument, and
`list_model_argument`, where the comparison only skips a cast to the type the value already has. Four were not seen to answer true: the
receiver of `pop` in `is_dict_method_call`, both tests of `numpy.fmod`, and a pointer to a list as the receiver of `count` or `index`.

Unit tests 1093/1093. Of the 607 tests with a true answer, the new ones included, 19 are KNOWNBUG or FUTURE and still fail. The other 588
pass under Bitwuzla or the solver their flags name, and 580 under Z3; the remaining eight give no verdict in 60 s, on master either. Not
run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 256. The tagged object test reads the IREP2 type (2026-12-24)

A value whose Python type is only known at run time is held in the list item model, `__ESBMC_PyObj`, with a tag for its type. Entries 249
to 256 moved the comparisons with the other model types; entry 256 is #13308. `type_handler::is_tagged_scalar_type`, which 88 lines of the
Python frontend call, still compared a legacy type with `get_tagged_object_type()`. It now reads the symbol name from the IREP2 type. The
callers are unchanged, and so is every refusal. It no longer looks the model up, so it is static and answers without a loaded model. Still
legacy: the comparison with the slice model in `converter_compare.cpp`, which follows both types first.

Evidence: an instrumented build compared the old and new answer at each call over 1618 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, chosen by a grep for list, tuple and numpy constructs or by test name; 1592 ask the
question, 199 get a true answer, and none disagrees. The `--goto-functions-only` output of those 199 is identical to master's, apart from
timings, temporary paths, `__file__`, `unpack` and `compvar` names.

The predicate was then made to answer false: 153 of the 192 tests with a true answer that are not KNOWNBUG change their result (for example
`github_10446_branch{,_fail}`). The test of a single caller was not broken on its own. A unit test covers the predicate.

Of the 199 tests with a true answer, seven are KNOWNBUG and still fail. The other 192 pass under Bitwuzla or the solver their flags name,
and 176 under Z3; the remaining 16 give no verdict in 60 s, on master either. Unit tests 1093/1094: `the scalar type tests name exactly one
Python type` crashes, on master too since #13133, and #13308 fixes it. Not run: the full python and numpy labels, SV-COMP, an instrumented
coverage build.

## 257. The remaining list and return-value type tests read the IREP2 type (2026-12-24)

Entries 254 and 255 left `tuple(x)` and `is_python_list_model_type`, which followed the pointee and compared the list struct itself, and
entry 250 left `returns_no_value`. Those now read the IREP2 type, with ten more places that asked the same question by another route: a
slice store, which compared followed types, and the tests in `get_var_assign`, `function_call/expr.cpp` and `function_call/builder.cpp`
that searched the struct tag for `__ESBMC_PyListObj`. They share `type_handler::is_list_type` and the new `is_list_model`, which also takes
the struct by name. `returns_no_value` moves from `util/lang` to `type_utils`, as only the Python frontend uses it.

One answer changes. The tag search also matched a user class whose name contains `__ESBMC_PyListObj`, so calling a method of one held in
an attribute was refused. It is now called as for any other class (`irep2_class_named_like_list_model{,_fail}`).

Evidence: an instrumented build compared the old and new answer at each of the 18 calls over 1121 `regression/python`, `numpy`,
`humaneval`, `python-intensive` and `python-contracts` programs, all of the last suite and a sample of the others; none of 5979 calls
disagrees. The `--goto-functions-only` output of 630 of them is identical to master's, apart from timings, temporary paths and `unpack`
names.

Each call was then made to answer false, one at a time. Existing tests change for eleven (for example `github_3623_1` for a dict rebound
to a list, `len_in_clause_pass` for `len` in a clause). The new `irep2_list_call_result_pop{,_fail}` pin the receiver of `f().pop()`, and
`irep2_return_value_none_unsupported` pins `__ESBMC_return_value` in a function returning `None`, which was reported as successful when its
test answered false. Unit tests cover both predicates.

A nineteenth, `type_handler::type_to_string`, came in with #13133 after those measurements and is converted too (pinned by
`isinstance_list_element`). It dereferenced null when the list model was not loaded, as in the unit test of the scalar type names.

Five are not pinned. The test of a name passed to `len` answers true without a verdict changing, as `len` asks again after converting its
argument. `.shape`, `.ndim` and `.size` of a tracked array held as a list, and a dict-typed argument of `len` that is a list, were not seen
to answer true.

Unit tests and the 339 tests that reach these comparisons, the new ones included, all pass under Bitwuzla or the solver their flags name.
Under Z3 4.8.12, before the merge of #13133, 331 of 337 passed, two of them given more than 60 s on a loaded machine; five give no verdict
in 60 s on master either, and `github_12978` failed until #13291. After it, only 18 of them were run again under Z3, and pass. Not run: the
full python and numpy labels, SV-COMP, an instrumented coverage build.

## 258. The tuple type test reads the IREP2 type (2026-12-25)

A Python tuple is a struct whose tag starts with `tag-tuple`. `tuple_handler::is_tuple_type`
read that tag from the legacy type, and nine places in the assignment, `len`, `min`/`max`, `sorted`, `random`, `sum`, `math.dist` and
lambda code repeated the test. `is_tuple_type` now reads the name of the IREP2 struct, is static, and also takes a `type2tc`; the nine
places call it. No refusal changed. Still legacy: the code that reads the components after the test, and the tests for the `Optional`,
dict and class structs.

Evidence: an instrumented build compared the old and new answer at each call over 1639 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, chosen by a grep for tuple constructs and lambdas, and a sample of the rest; none of
142781 calls disagrees. The `--goto-functions-only` output of the 487 programs with a true answer is identical to master's, apart from
timings, temporary paths, `__file__`, `unpack` and `compvar` names. The test now migrates the members of every struct it is asked about,
and `migrate_type` crashes on an array without a size; no program gave the frontend such a struct.

Each of the replaced tests was then made to answer false on its own, in up to 14 of the tests where it answers true. Existing tests
change verdict for all but two (for example `github_9790_len` for `len`, `github_3589` for `math.dist`, `github_12913` for a lambda). The
new `irep2_tuple_of_class_sort_unsupported` pins one of them, the refusal to sort tuples that hold a class with its own `__lt__`. The other
is not pinned: when the test of a name passed to `len` answers false, `len` asks again after converting its argument.
`irep2_class_named_like_tuple{,_fail}` fail if a class called `tuple_pair` is taken for a tuple, `irep2_tuple_of_int_sort` fails if no
struct is, and a unit test covers the predicate. `irep2_tuple_of_int_sort_fail` fails to verify either way.

After a merge of the master that holds entries 256 and 257, the 487 tests with a true answer and the five new ones give their expected
result under Bitwuzla or the solver their flags name; five of them are KNOWNBUG or FUTURE. Under Z3 491 do;
`github_10234_conflicting_member_lists_unsupported` gives no verdict in 60 s, on master either. Unit tests 1098/1098. The comparison of
answers and of GOTO output is from before that merge. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 259. The Optional struct test reads the IREP2 type (2026-12-25)

An `Optional` of a scalar or a tuple is a struct whose tag starts with `tag-Optional_`. `type_utils::is_optional_struct`, which most of the
Python frontend already called, read that tag from the legacy type, and six places in the attribute, subscript, `return` and call code
repeated the test. It now reads the name of the IREP2 struct and also takes a `type2tc`; the six places call it or `wrap_if_optional`. No
refusal changed. Entry 258 is the tuple test (#13344). Still legacy: the code that reads `is_none` and `value` after the test,
`should_skip_type_assertion` in `util/lang`, and the test in `python_lambda.cpp`, which searches for `Optional_` anywhere in the tag and
so also accepts a class with that in its name.

Evidence: an instrumented build compared the old and new answer at each call over 1430 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 830 a grep for `None`, `Optional`, `.get(` and similar constructs selects, and 600
of the rest. 1409 ask the question, 257 get a true answer, and none of 280355 calls disagrees. The `--goto-functions-only` output of all
1430 is identical to master's, apart from timings, temporary paths, `unpack` and `compvar` names and two temporaries named after an
address. The test now migrates the members of every struct it is asked about, and `migrate_type` crashes on an array without a size; no
program gave the frontend such a struct.

Each of the six places was then made to answer false, one at a time. Existing tests change for five (for example `github_9843{,_fail}`
for a subscript, `dict_get_struct_attribute{,_fail}` for an attribute, `optional_int_param{,_fail}` for an argument). The sixth, the result
of a call that is returned, had no test: the new `irep2_optional_return_call{,_fail}` pin it. `irep2_optional_bare_return{,_fail}` and
`irep2_optional_keyword_default{,_fail}` add a failing half for a bare `return` and for a default. Only the unit test pins that a class
named `Optional_pair` is not taken for an `Optional`: no program was found that gives the test such a class as a struct with a visible
effect.

Of the 257 tests with a true answer, three are KNOWNBUG and still fail. The other 254 and the six new ones pass under Bitwuzla or the
solver their flags name, and under Z3. Unit tests 1098/1098. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage
build.

## 260. The complex type tests read the IREP2 type (2026-12-25)

A Python `complex` is a struct named `complex`, or `complex64` for the NumPy scalar. `is_complex_type` and `is_complex64_type`, which entry
247 left, compared the tag of the legacy struct. They now ask `is_complex_struct` and `is_complex64_struct`, which take a `type2tc`, and
`complex_part`, `complex_member` and `complex_as_element` ask those directly. The new names are needed: IREP2 generates an
`is_complex_type(const type2tc &)` for the C `_Complex` kind, which is false for a Python `complex`. `complex_part` searched the name for
`complex64` and now compares all of it. No refusal changed. Still legacy: the callers, which hold a `typet`, and the dict struct test.

Evidence: an instrumented build compared the old and new answer at each call over 769 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 269 a grep for `complex`, `cmath` and imaginary literals selects, and 500 of the
rest. None of 179024 calls disagrees; 15267 answer true. The `--goto-functions-only` output of all of them is identical to master's, apart
from timings, temporary paths, `__file__`, `unpack` and `compvar` names. That build migrated the whole struct, which crashed the unit test
of `is_numpy_scalar_type` on a struct holding an array without a size. `migrate_struct_name` now migrates the name alone, and the output
of the 769 programs is the same again. `is_optional_struct` (entry 259) still has that limit and could use it.

The answers were then broken one at a time. `irep2_numpy_complex64_scalar{,_fail}` change verdict when `complex64` is not recognised,
`irep2_numpy_complex64_conjugate_unsupported` when the refusal is lost, and `irep2_class_named_like_complex64{,_fail}` when a class is
matched by a prefix of its name. The unit test pins each answer and the two widths.

Two defects, both on master too, are not fixed here. `complex(z)` of a `complex64` is not widened, so `complex(z) == 0.1 + 0.2j` verifies
although it is false in NumPy. A user class named exactly `complex64` is taken for the NumPy scalar.

Unit tests 1102/1102. Of the tests the grep selects, the new ones included, 224 give their expected result under Bitwuzla or the solver
they pin. Under Z3 210 do; the other 14 (complex powers, eigenvalues and nondeterministic complex values) give none within 100 s and
15 GB, as on master. Not run: the 46 THOROUGH `cmath` tests on the final code, the full python and numpy labels, SV-COMP, an instrumented
coverage build.

## 261. The dict type test reads the IREP2 type (2026-12-25)

A Python `dict` is a struct named `__python_dict__`. `python_dict_handler::is_dict_type`, which entry 260 left, compared the
tag of the legacy struct. It now reads the name of the IREP2 struct through `migrate_struct_name` (entry 260), is static, and also takes a
`type2tc`. `receiver_is_non_dict_object`, which repeated the test, calls it, and ten places drop a struct check that it already makes. No
refusal changed. Still legacy: the callers, which hold a `typet`, and the code that reads the tag of a class struct.

Evidence: an instrumented build compared the old and new answer at each call over 1825 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 1425 a grep for dict displays, annotations and methods selects, and 400 of the rest.
None of 78314 calls disagrees; 4493, in 924 programs, answer true. The `--goto-functions-only` output of all of them is identical to master's,
apart from timings, temporary paths, `__file__`, `unpack` and `compvar` names and a temporary named after an address.

The answers were then broken one at a time. `irep2_class_named_like_dict` changes verdict when a class is matched by a prefix of its name,
`irep2_dict_receiver_get` when no struct is a dict or every struct receiver is taken for an instance, and
`irep2_dict_update_class_unsupported` loses its refusal in the last two cases. The two `_fail` tests fail to verify either way. No test was
found that changes when `receiver_is_non_dict_object` takes every named receiver for a dict: `receiver_class_defines_method`, asked next,
answers for the classes tried.

Unit tests 1103/1103. The 924 programs with a true answer and the five new tests: seven are KNOWNBUG or FUTURE and still fail. Under Bitwuzla or
the solver their flags name the other 922 pass, `github_11484` in more than 100 s. Under Z3 904 do; the other 18 give no verdict in 100 s, on
master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 262. The class value, mask rows and model struct tests read the IREP2 type (2026-12-25)

Five tests ask whether a struct is one of the frontend's own models by its name. `type_handler::is_class_value_type` (a class known only at run
time) and `python_list::is_bool_mask_rows_type` (the rows a symbolic NumPy mask selects) compared the legacy tag. They now read the name of the
IREP2 struct through `migrate_struct_name` (entry 260) and also take a `type2tc`. So do the `__ESBMC_Py` exclusion in `converter_dunder.cpp` and
`is_empty_user_class_object_type`, which drops a second condition its first one implies. `is_optional_struct` migrates only the name, which lifts
the limit entries 259 and 260 record: a member may be an array without a size. No refusal changed. Still legacy: the `Optional_` search in
`python_lambda.cpp`, which also accepts a class with that in its name, `should_skip_type_assertion` in `util/lang`, the comparisons of two tags,
and the code that reads the name of a class.

Evidence: an instrumented build compared the old and new answer at each call over 1214 `regression/python`, `numpy`, `humaneval` and
`python-intensive` programs: those a grep for lambdas, `Optional`, dunder methods, masks and conditional classes selects, and a sample of the
rest. None disagrees. The `--goto-functions-only` output is identical to master's, apart from timings, temporary paths, `__file__`, `unpack` and
`compvar` names.

The answers were then broken one at a time. The new `irep2_class_value_compare{,_fail,_str_unsupported}` change result when no struct is a class
value; the refusal the last one pins had no test, and without it the program verifies. `irep2_numpy_mask_rows_shape` changes verdict when no
struct holds mask rows; its `_fail` half fails to verify either way. Unit tests pin the two predicates, `is_empty_user_class_object_type` and an
`Optional` with an unsized member. The `__ESBMC_Py` exclusion is not pinned: 276 of the 277 tests where it answers true keep their result
without it, and `python-intensive/list5` crashes on master as well.

One defect, on master too, is not fixed here: a user class whose name contains `__ESBMC_Py` is excluded as well, so `a + 4` on one that defines
`__add__` is reported as a violation.

Unit tests 1107/1107. Of the 467 tests where one of these answers is true or the `__ESBMC_Py` test is asked, the new ones included, seven are
KNOWNBUG and still fail. Under Bitwuzla or the solver their flags name the others pass, except `list5`, which crashes on master too. Under Z3
eight more give no verdict within 100 s and 15 GB, on master either. After a move to a newer master the unit tests, the Bitwuzla run and, under
Z3, only the new tests were repeated, with the same result. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 263. The name of a class reads the IREP2 type (2026-12-27)

`python_converter::class_name_of` gives the class that a struct, or a symbol type that refers to one, names. It read the legacy tag. It
now reads the name of the IREP2 type through `migrate_struct_name` (entry 260), is static, and also takes a `type2tc`. Twenty-three places
in the converter, call, dict, list and type-check code read the tag of a struct and removed its `tag-` prefix themselves; they call it. No
refusal changed. Still legacy: the callers, which hold a `typet`, and the places that use the tag with its prefix.

Evidence: an instrumented build compared the old and new answer at each call over 2785 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 2485 that define a class, THOROUGH tests left out, and 300 of the rest. None of
108320 calls disagrees. The `--goto-functions-only` output of all of them is identical to master's, apart from timings, temporary paths,
`__file__` and `unpack` and `compvar` names. One place is not reached: the label `build_type_assertion` gives a struct whose type has no
Python name.

The answer was then blanked at one place at a time in the tests that reach it. Existing tests change result for 16 of the 22 places that
are reached (for example `github_8457_method_eq{,_fail}` for a bound method, `dict_value_method_call{,_fail}` for a dict value,
`sklearn_predict_private_unsupported_fail` for the refusal of a private model attribute). New tests pin three more:
`irep2_class_method_named_like_str`, `irep2_missing_attribute_class_name{,_fail}` (the `_fail` half fails to verify either way) and
`irep2_del_instance_only_attribute_unsupported`. No test was found for the other three: the 416 tests that reach the attribute copy in
`register_function_argument`, the 119 that reach the parameter upgrade in `process_function_arguments` and the 14 that reach the method
lookup in `infer_type_from_any_annotation` keep their result without the name. A unit test covers both overloads and a struct with an
unsized member.

One defect, on master too, is not fixed here: `str(e)` compared with the exact text of a missing-attribute error reports an array bound
violation in `strcmp`.

Unit tests 1109/1109. Of the 2485 programs that define a class and the five new tests, 27 are KNOWNBUG and still fail, and
`ir_ieee_augassign_int_to_float_cvc5` needs a solver that was not built. Under Bitwuzla or the solver their flags name the other 2462
pass. Under Z3 eight give no verdict in 100 s, on master either. After a merge of a newer master the unit tests and 430 of the tests were
repeated under both solvers; one more, `complex_nondet`, gives no verdict under Z3, on master either. After a second merge, which brought in
entries 264 and 265, the unit tests and 276 of the tests pass, the latter under both solvers, and the `--goto-functions-only` output of 722 is
identical to master's. Not run: the THOROUGH tests, the python and numpy tests outside these, SV-COMP, an instrumented coverage build.

## 264. The annotation checks of `--is-instance-check` read the IREP2 type (2026-12-27)

`goto_check.cpp` adds a check that an assigned value is an instance of the annotated type. It followed and compared the legacy annotation,
and migrated only the operand it built. It now migrates the annotation first and works on the `type2tc`. `should_skip_type_assertion`, the
test for an annotation that admits no check, takes a `type2tc`, and `is_optional_struct` moves next to it, as `goto_check.cpp` had a copy. The
Python frontend holds a `typet` and asks `type_utils::should_skip_type_assertion`, which does not migrate a member or a pointee, as
`migrate_type` crashes on an array without a size. Two branches on a symbol type after `ns.follow` go: `follow` never returns one. No check
was dropped. Entry 263 is #13642. Still legacy: `symbolt::python_annotation_types`, which holds `typet`s, `build_isinstance_check` in
`python_typechecking.cpp`, and the `Optional_` search in `python_lambda.cpp`.

Two cases differ on paper. A pointer without a pointee migrates to a pointer to the empty type, for which no check is made. An `Optional`
struct is migrated before it is skipped, so one holding an array without a size would crash. No program was found whose annotation has either
type.

Evidence: an instrumented build compared the old and new answer at each call over 1200 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, run with `--is-instance-check`: the 446 that use `Any`, `Optional`, `Union` or the flag,
and a sample of the other annotated ones. None of 88785 annotations in `goto_check.cpp` and 41909 calls in the frontend disagrees. The
`--goto-functions-only` output of 600 of them, with the flag, is identical to master's, apart from timings, temporary paths, `__file__`,
`unpack` and `compvar` names.

The answers were then broken one at a time. The new `irep2_annotation_class{,_fail}` and `irep2_annotation_list_rebound{,_fail}` change result
when `goto_check.cpp` makes no check, `irep2_annotation_class` when `None` is not recognised, `irep2_annotation_list_rebound` when the pointer
to the list struct is not followed, `irep2_annotation_quoted_optional{,_fail}` when an `Optional` struct is checked, and
`irep2_annotation_without_check{,_fail}` when the frontend checks an `Any` or an unresolved annotation. Only the unit test pins that
`goto_check.cpp` skips those two, and that the frontend skips an `Optional` struct.

Three defects of the flag, on master too, are not fixed here. `a: A = A()` inside a function is reported as a violation, although it is not at
module level. `d: "int | None" = None; d = 3` crashes. `x: int = 7; x /= 2` is not reported.

## 265. The comparisons of two struct names read the IREP2 type (2026-12-27)

Entry 262 left the comparisons of two tags and the `Optional_` search in `python_lambda.cpp`. Three places compared legacy tags: the test that
an operand fits the annotated parameter of a dunder method, the identity test of an instance held by value with one held by pointer, and
`wrap_in_optional`. They now compare the names of the IREP2 structs through the new `struct_name_of`, which also replaces two copies of the same
lookup. The lambda code calls `type_utils::is_optional_struct`. Entries 263 (#13642) and 264 (#13649) are in open pull requests. Still legacy: the
callers, which hold a `typet`, and the code that reads the tag with its prefix.

One answer changes, towards a refusal. The `Optional_` search also matched a class with that in its name, so a lambda returning a member of an
Enum called `Optional_kind` was converted, and `int()` of the result, a TypeError in Python, verified. It is now refused as for an Enum of any
other name (`irep2_lambda_enum_named_like_optional_unsupported_fail`). Taking the body's type for every struct was tried and not kept: lambdas that
return an Enum member, a dict or a complex then convert, but `int()` of the result verifies.

Evidence: an instrumented build compared the old and new answer at each of the four places over 1571 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 721 a grep for lambdas, binary dunder methods and `None` selects, 700 that define a class
and compare, and 150 of the rest. 221 reach one of the places, and none of 521 calls disagrees. The `--goto-functions-only` output of all of them
is identical to master's, apart from timings, temporary paths, `__file__` and `unpack` and `compvar` names. After the lambda code was narrowed to
its final form, only the 333 programs with a lambda were compared again.

The answers were then forced one at a time. Existing tests change result for both answers of the identity test (`github_3642`, `class7`) and of
`wrap_in_optional` (`optional_int_param`, `github_8017`), for a dunder operand that fits (`github_12982_kinds{,_fail}`) and for a lambda that
returns an `Optional` or a tuple (`github_12913_fail`). A dunder operand that does not fit is not pinned: ESBMC then tries the reflected method,
where Python calls the first one, and `NotImplemented` is not supported. A unit test covers `struct_name_of`.

Defects on master too, not fixed here: `int()` of a complex, a dict or an Enum member held directly or returned by a `def` verifies, and so does
`assert f()` where a `def` returns `0j`.

Unit tests 1109/1109. Of the 221 tests and the new one, two are KNOWNBUG and still fail; the other 220 pass under Bitwuzla or the solver their
flags name, and under Z3, `github_8966_str` in more than 60 s on a loaded machine. Not run: the full python and numpy labels, SV-COMP, an
instrumented coverage build.

## 267. The assertions of `--is-instance-check` are built in IREP2 (2026-12-27)

Entry 264 left the Python frontend's own checks legacy. `python_typechecking::build_type_assertion` migrated and migrated back each operand, member,
dereference and comparison. It now migrates the value and the annotations once, builds the assertion on `expr2tc`, and migrates it back at the
`code_assertt`. The search for an `Optional` struct and the `None` test move to `util/lang/python_types.cpp`, as `goto_check.cpp` had a copy of both.
The copy's last arm, for a `None` type that is not a pointer, goes: `none_type()` is a pointer. No check was dropped. Entry 266 is in an open
pull request (#13697). Still legacy: `symbolt::python_annotation_types`, the callers, the label of the assertion, and the zero value that stands
for the type.

Two differences between the forms had to be kept out. The IREP2 `gen_zero` aborts on a struct with a member of empty type, such as
`tuple[int | str, int]`, where the legacy one leaves the member nil (`irep2_param_tuple_untyped_member{,_fail}`); `goto_check.cpp` uses the IREP2
one and aborts on a local variable of that type, on master too. `migrate_expr` types a symbol by the symbol table, which can disagree with the
declared type; the value keeps the declared one.

Evidence: an instrumented build compared the old and new checks of each assertion over 1201 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs, run with `--is-instance-check`: the 951 whose annotations name a container, `Any`, `Optional`,
`Union` or `None`, and 250 other annotated ones. 15572 agree. Five, in `github_2899`, `github_3658_4{,_fail}` and `github_3784_3`, differ only in the
type of the symbol, for the second reason above; GOTO conversion types it by the symbol table again, and the results are those of master. The
`--goto-functions-only` output of all of them is identical to master's, apart from timings, temporary paths, `__file__`, `unpack` and `compvar`
names.

The answers were then broken one at a time. `irep2_param_annotations` changes result when a class or the target of a pointer is not looked up, an
`Optional` is checked as a whole, `None` is not recognised or not tested, or no check is made; its `_fail` half when a class is not checked, and
`github_11722_optional_float_fail` when the wrong member is read for `None`. Not pinned: the `None` test beside the `T` of an `Optional` struct,
which cannot change a verdict as the type of its `value` is fixed. A unit test covers the two shared functions.

Two defects of the flag, on master too, are not fixed here. `def foo(x: Optional[int] = None): y = x` stops with an `irep2_cast_error`
(`github_2899` with the flag). A call `f(2.5)` for a parameter `Optional[int]` converts the argument and is not reported.
## 266. The remaining reads of a class tag read the IREP2 type (2026-12-27)

Entry 263 left the places that use the tag of a struct with its prefix. The reads in the attribute, call, `del`, class and tuple code now
ask `struct_name_of` (entry 265), and `get_members` asks `class_name_of`. The object of an attribute access gives its class from the struct or
symbol type that was migrated already, instead of a search of the legacy type for an `identifier`. No refusal changed. Still legacy: the
callers, which hold a `typet`, and the catch block in `python_exception_handler.cpp`, which writes the legacy `exception_id` from the tag.

Evidence: an instrumented build compared the old and new answer at each call over 2594 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs: the 2354 that define a class, THOROUGH tests left out, and 240 of the rest. None of
28979 calls disagrees. The `--goto-functions-only` output of all of them is identical to master's, apart from timings, temporary paths, names
made from an address and `compvar` numbers. Four places are not reached: the three errors for a struct that is not a tuple, and the class name
in `get_members`.

The answer was then replaced by a wrong name at one place at a time. Existing tests change result for a method call (`class-binding`), a class
attribute in a chain (`class10`), a class attribute of a new instance (`github_8243_class_attr{,_fail}`), the object of an attribute access
(`github_10365_type_fail`, `github_6243_dict_placeholder_no_crash`), `repr` (`str_default_object_repr{,_fail}`), the refusal of a misaligned
`self` (`github_8408_later_base_unsupported`) and of a tuple read at a variable index (`github_12446{,_fail}`). New tests:
`irep2_new_instance_class_attribute{,_fail}` and `irep2_str_calls_class_repr{,_fail}`. No test was found for three places: the class that
keys the attributes of `self`, the class symbol of `del`, which falls back to the type of the instance, and `get_var_classname`, which the
corpus reaches with a dict only.

Unit tests 1111/1111. Of the 2112 tests that reach one of the places, the new ones included, 22 are KNOWNBUG or FUTURE and still fail. Under
Bitwuzla or the solver their flags name the other 2090 pass. Under Z3 five give no verdict in 100 s, on master either (`github_10624_nondet`,
`github_8877_pow2_iterator_fail`, `tagged_arg_staticmethod_fail`, `tagged_attr_store_fail`, `tagged_attr_store_nested`). The dumps and the
calls were compared before a move to a newer master, the tests were run after it. Not run: the THOROUGH tests, the python and numpy tests
outside these, SV-COMP, an instrumented coverage build.

## 268. A symbol holds its annotation types in IREP2 (2026-12-27)

`symbolt::python_annotation_types`, which entries 264 and 267 left legacy, is a vector of `type2tc`. The Python frontend migrates each
annotation once, when it attaches it to the symbol, and `goto_check.cpp` no longer migrates it at each assignment. `to_irep` and `from_irep`
migrate at the disk, so the layout of a GOTO binary is the same. No check was dropped. Still legacy: the frontend's own
`annotation_type_cache_`, whose readers hold a `typet`, and `argument_matches_parameter` (`--strict-types`), which migrates an annotation back
to compare it, as `migrate_type` crashes on an argument whose type is an array without a size.

An annotation is now migrated in every program, not only under `--is-instance-check`. No annotation was found whose type does not migrate.

Evidence: the `--goto-functions-only` output with `--is-instance-check --strict-types` of 2596 `regression/python`, `numpy`, `humaneval`,
`python-intensive` and `python-contracts` programs is identical to master's, apart from timings, temporary paths, addresses, `__file__` and
`unpack` and `compvar` names: the 2196 with an annotation other than `int`, `float` and `bool`, THOROUGH tests left out, and 400 of the rest. So
is the output of 400 of them with their own flags only.

The answers were then broken one at a time. `irep2_annotation_class{,_fail}`, `irep2_annotation_list_rebound{,_fail}` and
`github_11722_optional_float_fail` change result when no annotation is stored, `github_7876` and the new `irep2_strict_union_class_list` also
when no member of a union matches an argument, and `irep2_strict_union_class_list_fail` when every argument matches. A unit test covers the
form on disk.

Unit tests 1113/1113. The 70 tests that use either flag pass under Bitwuzla and under Z3. So do 249 of 250 others with a structured annotation;
`ir_ieee_int_text_wide_cvc5_fail` needs a solver that was not built. Not run: the full python and numpy labels, SV-COMP, an instrumented
coverage build.

## 269. The temporaries read back by the converter are built in IREP2 (2026-12-29)

At 17 places the Python frontend built a symbol with `build_symbol` or `symbol_expr` and migrated it at once, to test a temporary it had just
declared: the size of a dict, the index of a key or a character, the result of a list model. They now call `symbol_expr2tc`, which gives the
same type, name and level for a symbol in the symbol table. The `migrate_census.sh` total for `src/python-frontend` falls from 683 to 666. The
18th place, the comparison of two sets in `python_list::compare`, stays legacy: #13967 moves it. Still legacy: the `code_*t` statements around
the tests, whose operands are `exprt`.

Evidence: the `--goto-functions-only` output of 1885 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs, chosen by a grep
for the constructs concerned plus 150 of the rest, THOROUGH tests left out, is identical to master's, apart from timings, temporary paths,
`__file__` and names made from an address. 15 of them stop before a program is printed. 707 reach one of the places.

The symbol was then replaced by a zero at one place at a time. A test changes result for each. None of the tests above reached the assertion of a dict, or
pinned the index of a character known only at run time, before `irep2_assert_dict{,_fail}` and `irep2_str_index_runtime{,_fail}`; their `_fail` halves
change result when the symbol is replaced by 100.

Unit tests 1140/1140. 190 tests that reach a place, about 15 for each and the new ones included, pass under Bitwuzla or the solver their flags
name, and under Z3. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 270. The C scalar types of the converter come from the IREP2 constructors (2026-12-29)

At 52 places the Python frontend built a legacy `int`, `char`, `size_t`, `long long`, `double` or `bool` type and migrated it at once. They now
call `int_type2()` and its siblings in `c_types.h`, or `get_bool_type()`. The legacy constructors set neither `#cpp_type` nor `#constant`, so
the types are the same; a unit test in `migrate.test.cpp` compares each pair for LP64, and for ILP32 with an unsigned `char` and fixed-point
floats. The `migrate_census.sh` total for `src/python-frontend` falls from 666 to 614. Three places of this kind are left, in lines that open
pull requests changed: one each in `converter_stmt.cpp`, `string_method_handler.cpp` and `dict_methods.cpp` (#13969). Still legacy: the
constants built with `gen_zero`, `from_integer` and `from_double` and migrated at once.

Evidence: the `--goto-functions-only` output of 762 `regression/python`, `numpy`, `humaneval`, `python-intensive` and `python-contracts`
programs, sampled over 22 constructs, is identical to master's, apart from `__file__` and `unpack` names made from an address.

A build that reports each place showed which tests reach it. Three pairs were added for places the sample missed: `irep2_dict_param_key`,
`irep2_range_counter_join` and `irep2_mask_rows_direct_size`, each with a `_fail` half. They change result when the type is replaced by a wrong
one, except `irep2_dict_param_key_fail`. The two types in `build_runtime_list_len_expr` are not reached: no program was found that gives a numpy
name the list model type there. The one in `symbol_to_string` is reached by an f-string of a `bytes` name, but no test pins it, as ESBMC gives
the wrong text: `f"{b}" == "b'abc'"` fails for `b = b"abc"`, on master too.

Unit tests 1135/1135. 174 tests, up to eight for each place and the new ones included, were run with a limit of 100 s: 173 pass under Bitwuzla or
the solver their flags name, and 167 under Z3. The others (`github_10481_ir_clause` under both; `github_3637`, `math_pow_domain_fail` and four
`np_linalg_*` tests under Z3) give no verdict in that time, on master either. Not run: the full python and numpy labels, SV-COMP, an
instrumented coverage build.

## 271. The integer constants of the converter come from the IREP2 constructors (2026-12-29)

At 16 places the Python frontend built an integer constant with the legacy `from_integer` or `gen_zero` and migrated it at once. They now call
the IREP2 overloads, which give the same constant; a unit test in `migrate.test.cpp` compares them for LP64 and for ILP32 with an unsigned
`char`, including values that wrap. The `migrate_census.sh` total for `src/python-frontend` falls from 617 to 600. Still legacy: `from_double`,
which has no IREP2 overload; the `gen_zero` of a type that may be a `str`, a struct or an array; and the operand `python_set.cpp` passes to
`c_implicit_typecast_arithmetic`.

Evidence: the `--goto-functions-only` output of 273 `regression/python`, `numpy` and `humaneval` programs is identical to master's, apart from
`__file__` and names made from an address: 213 that reach one of the places, the new tests included, and 60 that do not.

A build that reports each place found no test in the sample for the unpacking of an array, the run-time index of a column and `isspace` on a
character. `irep2_array_unpack`, `irep2_column_runtime_index` and `irep2_isspace_runtime_char` reach them, each with a `_fail` half. Replacing
the constants by wrong ones, one at a time, changes the result of at least one test at each place, after `irep2_startswith_one_char{,_fail}` and
`irep2_erased_int_operand{,_fail}` were added, but for three: the zeros that initialise the two kinds of view layout variables, and the type
id in `require_stored_types`. A wrong constant there changes the GOTO program, not a verdict.

Unit tests 1137/1137. 98 tests, up to 14 for each place, pass under Bitwuzla or the solver their flags name, and under Z3. So do the four
tests added later. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 272. The other constants of the converter come from the IREP2 constructors (2026-12-29)

At 23 places the Python frontend built a legacy constant with `gen_zero`, `from_integer`, `from_double` or `false_exprt` and migrated it at once.
They now call the IREP2 forms. `from_double` had none, so `arith_tools.h` gains one, which refuses a type that is not a `floatbv`, as the legacy
one does: under `--fixedbv` the negation of a complex number still stops with `from_double: unsupported type`. Section 271 landed first and holds
10 of the 23; the merge keeps its form of them. The `migrate_census.sh` total for `src/python-frontend` falls from 600 to 588. The evidence below
is for the 23, measured before the merge.

Still legacy: the infinity in `sqrt_for_half_power` (`python_math.cpp`). The legacy `from_double` gives a double whatever type it is asked for, so
for a `float32` base the program holds `(float)+INFINITY`, and the IREP2 form would drop the cast. Also the zeros of a rebound name
(`converter_stmt.cpp`), of an `Optional` payload (`converter_types.cpp`) and of an annotation (`python_typechecking.cpp`), as the IREP2 `gen_zero`
aborts on a type it has no zero for, where the legacy one leaves it nil; and the two nil values in `python2goto.cpp`.

Evidence: the `--goto-functions-only` output of 1670 `regression/python`, `numpy`, `humaneval`, `python-intensive` and `python-contracts`
programs, sampled over 12 constructs, is identical to master's, apart from `__file__`, and `unpack` and `compvar` names, which differ between two
runs of master too. That build also reported each place it reached; 431 programs reach one, and they were compared again without the reports.

The constant was then replaced by a wrong one at one place at a time. A test changes result for 19 of the 23. New tests, each with a `_fail` half:
`irep2_any_holding_str`, `irep2_complex_of_conditional_str`, `irep2_conj_of_variable`, `irep2_one_char_compare` and `irep2_startswith_variable`.
No test was found for the other four: the flag of an unbound global, whose reads the preprocessor guards too; the first values of the layout of a
numpy view (two places), which are stored again before they are read; and the element type in a comparison of nested lists, where a wrong one only
selects the slower model.

Unit tests 1138/1138. 144 tests, up to 12 for each place and the new ones included, were run with a limit of 100 s: all pass under Bitwuzla or the
solver their flags name, and 141 under Z3. The others (`github_10552_half_power{,_fail}`, `power16`) give no verdict in that time, on master
either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 273. The scalar types the converter keeps in a local come from the IREP2 constructors (2026-12-30)

At 16 places the Python frontend migrated a scalar type it had first stored in a legacy variable or got from `get_typet("float", 0)`. They now call
`signed_size_type2()`, `get_int64_type()`, `double_type2()` or `long_long_int_type2()`: nine in `list_access.cpp`, four in `function_call/expr.cpp`,
two in `complex_handler.cpp` and one in `type_handler.h`. The unit tests of sections 270 and 271 already compare these types and their constants
with the legacy ones. The `migrate_census.sh` total for `src/python-frontend` falls from 588 to 572, without the change of section 273, which is in
another pull request (#14238). The legacy variables stay where a `build_typecast` still needs them.

Evidence: the `--goto-functions-only` output of 959 `regression/python`, `numpy`, `humaneval`, `python-intensive`, `python-contracts` and
`python-coverage` programs, sampled over 11 constructs, is identical to master's, apart from `__file__` and `unpack` and `compvar` names, which
differ between two runs of master too. Tests in the sample reach all 16 places.

The type was then replaced by a wrong one at one place at a time. A test changes result for nine of them, two after
`irep2_bytes_slice_far_bound` and `irep2_slice_far_bound_step`, each with a `_fail` half, were added: no test had a slice bound outside 32 bits. No
test was found for the other seven. In `list_access.cpp` they are the length of a reversed slice, the span of a slice, whose operands are already
clamped, and the zero of two index checks. In `function_call/expr.cpp` they are the domain checks of `log`, `sqrt` and `acos`.

Unit tests 1141/1141. 142 tests, up to 14 for each place and the new ones included, pass under Bitwuzla or the solver their flags name, and 139
under Z3. The others (`np_linalg_complex_input_real_parts_edge`, `complex_nondet_abs_conj`, `github_3637`) give no verdict in 100 s, on master
either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 274. The list and int types of the converter come from the IREP2 constructors (2026-12-30)

`type_handler` built the pointer to the list model in IREP2 and lowered it, and six places migrated the result back. `get_list_type2()` now gives
the IREP2 type, and `get_list_type()` lowers it. `python_int_type2()` does the same for the type of a Python `int`, which three places migrated.
The three places that section 270 left to other pull requests call `size_type2()`, `int_type2()` and `char_type2()`. The `migrate_census.sh` total
for `src/python-frontend` falls from 588 to 576. Two unit tests in `irep2_type_roundtrip_test.cpp` compare the new functions with the legacy
types, the `int` one with and without `--ir`.

Evidence: the `--goto-functions-only` output of 1398 `regression/python`, `numpy`, `humaneval`, `python-intensive`, `python-contracts` and
`python-coverage` programs, sampled over 8 constructs, is identical to master's, apart from `__file__`, and `unpack` and `compvar` names, which
are made from an address.

A build that reports each place found tests in the sample for all 12. The type was then replaced by a wrong one, or the constant by a wrong one, at
one place at a time. A test changes result for eight of them, two after `irep2_setdefault_str_variable` and `irep2_ir_big_int_is`, each with a
`_fail` half, were added. The other four are the list type of the `keys` member in the three truth tests of a dict, where a wrong pointee does not
change a verdict, and the one in `handle_assignment_type_adjustments`, whose condition already excludes every pointer.

## 275. The complex struct of the converter comes from the IREP2 constructors (2026-12-30)

`get_complex_struct_type2()` builds the struct of a Python `complex` in IREP2; the six places that migrated `get_complex_struct_type()` call it.
Four more places migrated a fixed type: the `float` of a `complex64` component (two), and the types of `None` and `Any`. They now call
`float_type2()` and `pointer_type2tc`. The `migrate_census.sh` total for `src/python-frontend` falls from 560 to 550. `get_complex_struct_type()`
stays for the callers that build legacy arrays and index expressions. Two unit tests in `irep2_type_roundtrip_test.cpp` compare the new types with
the migrated ones, and the lowered complex struct with that of the migrated one.

Evidence: the `--goto-functions-only` output of 523 `regression/python` and `numpy` programs, which include every test there that mentions a complex
number, THOROUGH ones left out, is identical to master's, apart from `__file__` and `unpack` and `compvar` names. 33 of them stop before a program
is printed. Tests among them reach all ten places.

The type was then replaced by a wrong one at one place at a time. A test changes result for eight of them. No test was found for the type symbol
`tag-complex` in `get_typet`, or for the null value of a call to a method of an unknown class, which `github_9530{,_fail}` reach: the call itself
is reported.

Unit tests 1146/1146. 75 tests, up to 12 for each place, pass under Bitwuzla or the solver their flags name, and 72 under Z3. The others
(`np_linalg_complex_input_order_fail`, `np_linalg_runtime_eig_3x3_success`, `harness_cmath_abs`) give no verdict in 100 s, on master either. Not
run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 276. The complex types of the converter come from the IREP2 constructors (2026-12-30)

The struct of a Python `complex` was built as a legacy type, and six places migrated it. `get_complex_struct_type2()` now builds it in IREP2, and
`get_complex_struct_type()` lowers it. The two places that migrated the 32-bit float of a `complex64` part call `float_type2()`. The
`migrate_census.sh` total for `src/python-frontend` falls from 560 to 552. `complex_type_test.cpp` compares the new type and its lowered form with
the legacy struct, and checks the type a `complex64` part is read with.

Evidence, measured on `ab7d914816`, before sections 273 and 274 were merged: the `--goto-functions-only` output of 520 programs from the Python
suites, all 268 that mention `complex`, an imaginary literal or `cmath` and 252 others, is identical to master's, apart from `__file__`, and
`unpack` and `compvar` names. 32 of the 520 stop with a conversion error, the same one on both.

A build that reports each place found that 236 of the 268 reach one, and that they reach all eight. The type was then replaced by a wrong one at one
place at a time. A regression test changes result for seven of them. For the eighth, the `tag-complex` symbol, none was found; a unit test in
`complex_type_test.cpp` checks its tag.

Of the 268 tests, 258 pass under Bitwuzla or the solver their flags name, and 252 under Z3. The others give no verdict in 100 s, or run out of
16 GB of memory (six under Z3), on master too. After the merge, unit tests 1145/1145, and the 216 of those tests outside `python-intensive` that
gave a verdict before pass under both solvers. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 277. The C model functions the converter declares take IREP2 types (2026-12-30)

Twelve places built the type of a function as a legacy `code_typet` and migrated it: nine for the C models of strings and lists, and three for
`python_init`, `python_user_main` and `__ESBMC_main`. `function_type2()` now builds it in IREP2. Three of the twelve, in `string_builder.cpp`,
repeated `char_ptr_model_function()` and call it instead. The `migrate_census.sh` total for `src/python-frontend` falls from 550 to 539.
A unit test in `irep2_type_roundtrip_test.cpp` compares the new types with the migrated ones, and fails when the helper adds an ellipsis.

Evidence: the `--goto-functions-only` and `--symbol-table-only` output of 544 `regression/python`, `numpy`, `humaneval`, `python-contracts` and
`python-coverage` programs, sampled over 11 constructs, is identical to master's, apart from `__file__` and `unpack` and `compvar` names, which
differ between two runs of master too. 32 of them stop before a program is printed. The sample reaches every place but one: no program was found
that declares `strchr`, for a character in a string.

Unit tests 1148/1148. 71 tests, up to 12 for each model function, pass under Bitwuzla or the solver their flags name, and 70 under Z3. The other
(`humaneval_144`) gives no verdict in 100 s, on master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 278. The remaining fixed types of strings come from the IREP2 constructors (2026-12-30)

Two places migrated `get_typet("str", 0)`, the type `isinstance` compares an untyped value with; `untyped_str_type2()` now builds it in IREP2.
Four more take a fixed type from its constructor: the `char *` of a `strcmp` argument, the index of a numpy row, the first character of an enum
member's name, and the empty type of a character read through a pointer. The symbol that holds the name of an enum member takes the type of its
value. Four `set_type` calls on local symbols in `handle_complex` and `extract_string_from_symbol` are removed: `extract_string_from_symbol` reads
only the value. The `migrate_census.sh` total for `src/python-frontend` falls from 539 to 527, one of them in a comment.

Evidence: the `--goto-functions-only` output of 765 `regression/python`, `numpy`, `humaneval`, `python-contracts` and `python-coverage` programs,
sampled over 11 constructs, is identical to master's, apart from `__file__` and `unpack` names. A build that reports each place found that the sample
reaches all of them. The `--symbol-table-only` output of 59 programs, up to 16 for each place, is identical too.

The type, or for the numpy row the index, was then replaced by a wrong one at one place at a time. A test changes result for the two `isinstance`
types and the numpy index, the GOTO program changes for `char *`, and the symbol table for the name of an enum member. Neither a test nor the GOTO
program changes for its first character or for the empty type; a unit test in `irep2_type_roundtrip_test.cpp` compares the empty type with the
migrated one, and another does so for `untyped_str_type2()`.

Unit tests 1150/1150. The 59 tests pass under Bitwuzla or the solver their flags name, and under Z3. Not run: the full python and numpy labels,
SV-COMP, an instrumented coverage build.

## 279. The casts the converter migrates at once are built in IREP2 (2026-12-30)

At 20 places the Python frontend called `build_typecast`, which builds a cast in IREP2 and lowers it, and migrated the result back:
16 in `list_access.cpp`, for the position of an index, the bounds of a slice and the elements of a mixed list, two in
`list_strided_consumers.cpp`, for the mean of a view, and two in `builtins.cpp`, for `min` and `max` in a lambda. They now call
`build_typecast2()`, which returns the IREP2 cast; `build_typecast` and `build_plain_typecast` call it too. The `migrate_census.sh` total for
`src/python-frontend` falls from 527 to 506. A unit test in `irep2_type_roundtrip_test.cpp` compares the new cast with the migrated one.

Evidence, measured on `a5cc740dce`: the `--goto-functions-only` output of 666 `regression/python`, `numpy`, `humaneval`, `python-contracts` and
`python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 358 of them reach one of the
places, and they reach every one.

One was then added to the cast at one place at a time. A test changes result for 14 of the 20. For the other six, 4 to 28 tests each, none
did, but the GOTO program changes: the bounds of `build_nonnegative_slice_span` (two), the length in `index_out_of_range` and in
`normalize_positive_slice_bound_expr`, the length in the index check of a `str`, and the second operand of `min` and `max`.

After the merge with `44c754c88c`, unit tests 1151/1151, and the 358 tests pass under Bitwuzla or the solver their flags name, and under Z3.
Not run: the GOTO comparison after that merge, the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 280. The reads the converter migrates at once are built in IREP2 (2026-12-30)

At 15 places the Python frontend built a legacy read or constant and migrated it at once. Seven are struct members: `count`, `index` and `sum` of a
tuple, the `count` of a numpy mask's rows (two) and the `type_id` of a list element. They call `build_member2()` or `build_deref_member2()`, which
`build_member` and `build_deref_member` call too. Five are symbols or the address of one: the result of a set comparison, the exception in flight,
the tag of its class, and the name of an enum member (two). Three are the constants 0.0, 1.0 and infinity in `cmath` and in `pow(x, 0.5)`. The
`migrate_census.sh` total for `src/python-frontend` falls from 506 to 491. A unit test in `irep2_type_roundtrip_test.cpp` compares the new members
with the migrated ones.

Two kinds of place stay legacy. The `SIZE_MAX` a dict lookup is compared with (two) keeps its decimal spelling in `#cformat`, so the IREP2 constant
prints as `0xFFFFFFFFFFFFFFFF` in the GOTO program. The negated call in `handle_function_call_assertion` is reached by none of the 253 tests with an
`assert not f(...)`.

Evidence, measured on `753edd468d`: the `--goto-functions-only` output of 678 `regression/python`, `numpy`, `humaneval`, `python-contracts` and
`python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 74 of them reach one of the places, and
they reach every one.

The value was then replaced by a wrong one at one place at a time. A test changes result for 13 of the 15, two of them, the constants of `cmath`,
after `irep2_cmath_asinh_imaginary{,_fail}` was added: a wrong guard selects the C model, where ESBMC crashes, as it does on master for
`cmath.asinh(2j)`. No test changes result for the `type_id` of a list element, where a wrong one selects the slower model, or for the exception in
flight.

Neither side of the source check that `build_member` now takes from `build_member2` is dead: the unit test reaches both.

After the merge with `7cbe3589ed`, unit tests 1153/1153, and the 74 tests pass under Bitwuzla or the solver their flags name, and 70 under Z3. The
others (`power8`, `power16`, `github_10552_half_power{,_fail}`) give no verdict there in 100 s or run out of memory, on master either. Not run: the
GOTO comparison after that merge, the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 281. The tuple elements and complex parts the converter migrates at once are built in IREP2 (2026-12-31)

At nine places the Python frontend built a legacy value and migrated it at once. Two are the elements of a tuple whose padding is stripped or that
is sliced; they call the new `get_tuple_element2()`. One is the order of two nested tuples, which `lex_lt` now returns in IREP2. Four are parts of a
complex number: both in `cmath.log`, the real part in the guard of the inverse functions of `cmath`, and the imaginary part in `np.conj`. The last two
are the float that `int()` tests for infinity and NaN. The `migrate_census.sh` total for `src/python-frontend` falls from 488 to 484.
Unit tests in `irep2_type_roundtrip_test.cpp` and `complex_type_test.cpp` compare the new elements and parts with the migrated ones, on both sides
of the branch for a tuple literal.

The chain that selects a tuple element by a variable index stays legacy: it compares the legacy types to choose how to build each step.

Evidence, measured on `176cbd4a35`: the `--goto-functions-only` output of 326 `regression/python`, `numpy`, `humaneval`, `python-contracts` and
`python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 18 of them print no function. 26 reach one
of the places, two of them new, and they reach every one; the others are a random sample of the 1467 programs searched for the constructs.

The value was then replaced by a wrong one at one place at a time. A test changes result for all nine, two of them, the infinity and NaN tests of
`int()`, after `irep2_int_of_tagged_nonfinite{,_fail}` was added.

Unit tests 1154/1154. The 26 tests pass under Bitwuzla or the solver their flags name, and under Z3. So do 127 other tests on tuples, complex numbers
and tagged values under the first, and 123 under Z3; the other four (`np_linalg_eig_complex_pair_success`, `np_linalg_eig_complex_3x3_success`,
`np_linalg_complex_input_order_fail`, `np_linalg_complex_input_real_parts_edge`) give no verdict there in 110 s, on master either. Not run: the full
python and numpy labels, the tests that need cvc5, SV-COMP, an instrumented coverage build.

## 282. The calls the converter migrates at once are built in IREP2 (2026-12-30)

At 11 places the Python frontend built a call, a read or a cast in IREP2, lowered it, and migrated it back. Seven are calls: `__ESBMC_float_is_or_eq`
for two container members, and `__ESBMC_list_size`, `__ESBMC_list_is_tuple` (four) and the list comparison itself, for `==` on lists and for
`isinstance(x, list)`. Four are in `extract_pyobject_value`: the `type_id` of an element (two), and the integer or the pointer its `value` points to.
They call `build_call_expr2()`, `build_call2()`, `build_dereference2()` or `build_deref_member2()`, and the legacy forms of the first three now call
them too. The `migrate_census.sh` total for `src/python-frontend` falls from 488 to 477. A unit test in `irep2_type_roundtrip_test.cpp` compares the
new nodes with the migrated ones.

The calls of `strncmp`, `isspace` and a user's `__contains__` stay legacy: the converter sets a location on them, which `side_effect_function_call2tc`
does not take.

Evidence, measured on `176cbd4a35`: the `--goto-functions-only` output of 844 `regression/python`, `numpy`, `humaneval`, `python-contracts` and
`python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 163 of them reach one of the places, and
they reach every one.

The value was then replaced by a wrong one at one place at a time. A test changes result for 10 of the 11. A wrong list size only selects the list
model instead of the unrolled comparison; no test changes result, but the GOTO program does.

Unit tests 1154/1154. The 163 tests pass under Bitwuzla or the solver their flags name, and 160 under Z3. The others (`str_of_symbolic_float{,_fail}`,
`view_general_copied_builtin_success`) give no verdict there in 100 s, on master either. Not run: the full python and numpy labels, SV-COMP, an
instrumented coverage build.

## 283. A guarded raise takes its condition in IREP2 (2026-12-31)

`emit_guarded_raise` takes a legacy condition, and at 13 places the Python frontend built the condition in IREP2 and lowered it for the call. An
overload now takes the IREP2 condition and lowers it once. The places are the guards of a method called on `None`, of `int()` of `None`, an infinity
or a NaN, of `float()` of `None`, of an int too large for a float, of `int.to_bytes` (two), of `x + s` with an untyped `x`, of a power (two), of the
order of two tuples, and of `math.log(x, base)`. The lowered node is the same, so no GOTO program changes.

The calls to `migrate_expr_back` and `migrate_type_back` in `src/python-frontend` fall from 290 to 278, and those to `migrate_expr` and `migrate_type`
stay at 473. The TOTAL that `migrate_census.sh` prints is the second number alone: its forward pattern does not match the `_back` names, which it then
subtracts. So it stays at 473 here, and the totals in the earlier entries leave out the back-migrations.

The callers that build a legacy condition keep the legacy overload.

Evidence, measured on `02f2ef00fb`: of 328 `regression/python`, `numpy` and `humaneval` programs, 214 print functions under
`--goto-functions-only`, and their output is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. Of the other 114, the
frontend refuses 105, with the same error on master, and nine need cvc5, which was not built. 55 of the 214 reach one of the places, and they reach
every one. The condition was then negated at one place at a time. A test changes result for all 13.

Unit tests 1158/1158. The 56 tests that reach a place pass under Bitwuzla or the solver their flags name, and 52 under Z3. The others
(`humaneval_124`, `humaneval_144_fail`, `github_10552_half_power{,_fail}`) give no verdict there in 100 s, on master either. Not run: the full python
and numpy labels, SV-COMP, an instrumented coverage build.

## 284. The bounds of a list slice are computed in IREP2 (2026-12-31)

`handle_range_slice` resolves each bound of a list slice in up to five steps (the default, the size added to a negative value, the choice for a bound
that may be `None`, and the two clamps), and lowered and migrated the value back between them. It now builds the bound in IREP2 and lowers it once.
`resolve_fixed_axis_index` did the same with the run-time index of a numpy column, between the index and its check. The calls to `migrate_expr` in
`list_access.cpp` fall from 15 to 6 and those to `migrate_expr_back` from 24 to 21, and the `migrate_census.sh` total for `src/python-frontend` from
473 to 464.

Evidence, measured on `18547895d6`: of 544 `regression/python`, `numpy`, `humaneval` and `python-intensive` programs with a slice or an array index,
513 print functions under `--goto-functions-only`, and the output of all 544 is identical to master's, apart from `__file__`, and `unpack` and
`compvar` names. 86 of them slice a list this way and four index a column at run time. A build with coverage of `list_access.cpp` reaches every line
added.

One value was then replaced by a wrong one at 15 places, one at a time. A test changes result for 14 of them, two, the lower and the upper check
of a column index, after `irep2_column_index_error{,_fail}` was added: the array bounds check reports the same index when the `IndexError` is lost.
For the last, the final position of a slice with a negative step, tests that take 2 s give no verdict in 100 s.

Unit tests 1159/1159. The 90 tests, and three more on constant column and fancy indices, pass under Bitwuzla or the solver their flags name, and 90 of
the 93 under Z3. The others (`list_slice_literal_call_fail`, `list_copy_slot_rebind`, `dynamic_type_scalar_tag_list_slice_fail`) give no verdict there
in 100 s, on master either. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build of the whole tree.

## 285. Negated and combined conditions use the IREP2 builders (2026-12-31)

At 14 places the Python frontend migrated a condition, built one `not`, `and`, `or` or `=` node over it, and lowered the result. `build_not`,
`build_and`, `build_or` and `build_equal` in `python_expr_builder.cpp` do exactly that, so these places now call them. They are `not in` (a user's
`__contains__`, a list, a string, a dict), the exit of a `while` whose condition needs statements first, `while not f()`, the short circuit of `or`,
the guard of `float()` on a string, the push into a set, the fold of `any()` and `all()`, and the search of a string in an array of characters.
`make_binary_bool_expr`, which chose the node by name, is removed; its callers named only `=`, `and` and `or`. The not-found index of a dict lookup
(two places) is now an IREP2 constant. It keeps its `cformat`, without which the GOTO program prints it in hexadecimal.

The `migrate_census.sh` total for `src/python-frontend` falls from 464 to 449.

`handle_function_call_assertion` builds the same negation for `assert not f()`, but none of 1077 programs searched, 150 of them chosen for that
statement, reaches it. It is unchanged, and a candidate for removal.

Evidence, measured on `ccc00d2f2f`: the `--goto-functions-only` output of 931 `regression/python`, `numpy`, `humaneval`, `python-intensive`,
`python-contracts` and `python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 38 of them print no
function. Together they reach every changed place. The condition was then negated at one place at a time. A test changes result for all of them,
the `while not f()` condition and two steps of the string search after `irep2_while_not_call{,_fail}` and `irep2_symbolic_substring{,_fail}` were added.

Unit tests 1159/1159. A selection of 153 tests that reach a changed place passes under Bitwuzla or the solver their flags name, and under Z3. Not run:
the full python and numpy labels, SV-COMP, an instrumented coverage build.

## 286. List elements are read and compared in IREP2 (2026-12-31)

`extract_pyobject_value` and `int_or_whole_float_element` built the parts of a list element read in IREP2, lowered each one, and migrated it back for the
next step. They now build the read in IREP2 and lower it once: a float from `__ESBMC_float_buf` (`read_float_buf`), an element that may be an int or a
float, a float read through a `list[int]` annotation with its assertion, and an element of erased type. The two comparisons of list elements,
`fast_elem_equality` and the one for nested lists, cast to double in IREP2. The last steps of `extract_pyobject_value`, which cast or dereference to
the element type, stay legacy: they restore type attributes that `migrate_type` drops.

The `migrate_census.sh` total for `src/python-frontend` falls from 449 to 448. The gain is in the round trips inside the builders, which it does not
count.

Evidence, measured on `d4e19d8751`: the `--goto-functions-only` output of 676 `regression/python`, `numpy`, `humaneval`, `python-intensive`,
`python-contracts` and `python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 40 of them print no
function. Together they reach every changed place. One value was then replaced by a wrong one at 12 places, one at a time. A test changes result for
all of them, three after `irep2_list_eq_uint64{,_fail}` (two integer types), `irep2_list_param_float_element{,_fail}` (the assertion) and
`irep2_erased_key_read{,_fail}` (a string of erased type) were added.

Unit tests 1159/1159. The 208 tests selected for the changed code pass under Bitwuzla or the solver their flags name, and under Z3. Not run: the full
python and numpy labels, SV-COMP, an instrumented coverage build.

`[uint256(5)] == [5]` is a false alarm, on master too: the 256-bit read of the element is reported as misaligned.

## 287. `startswith`, `endswith` and the `isspace` of a character are built in IREP2 (2027-01-01)

`handle_string_startswith`, `handle_string_endswith` and `handle_char_isspace` built each call (`strlen`, `strncmp`, `isspace`) and each step of the
offset with a builder that lowers its result, then migrated the parts back for the final condition. They now build everything in IREP2 and lower it
once. A new overload of `build_call2` takes IREP2 operands and the location of the call, which the GOTO program prints for the `DECL` and the call.

The `migrate_census.sh` total for `src/python-frontend` stays at 448. The gain is in the round trips inside the builders, which it does not count.

The `strchr` call that `handle_string_membership` makes for a character is unchanged: none of the 423 programs below reaches it. It is a candidate for
removal.

Evidence, measured on `70bf7b7f86`: the `--goto-functions-only` output of 423 `regression/python`, `numpy`, `humaneval`, `python-intensive`,
`python-contracts` and `python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. The tests named
in `COV_TESTS.d` cover every added line. The code was then broken in 11 ways, one at a time. A test changes result for 10 of them,
three after `irep2_endswith_runtime{,_fail}`, `irep2_startswith_runtime_length{,_fail}` and `irep2_isspace_separator_char{,_fail}` were added. The
last, the check for an empty prefix, changes nothing: the model of `strncmp` returns 0 for a length of 0.

Unit tests 1160/1160. The 48 tests that reach a changed function pass under Bitwuzla or the solver their flags name, and under Z3. Not run: the full
python and numpy labels, SV-COMP.

## 288. The arithmetic of complex numbers is built in IREP2 (2027-01-01)

`complex_handler.cpp` lowered every product and migrated it back for the next step, so `z ** 15` did so seven times. The product, the quotient and
the exponential now take IREP2 operands, and a power, a product, a quotient and a conjugate are lowered once. The product was written twice, in
`complex_mul` and in `handle_binary_op`; one is left. `complex_value()` in `type_handler.h` builds the struct, for `make_complex` too, and
`python_expr::rounding_mode()` is now shared.

`abs(z)` stays legacy. Built in IREP2, its nodes name their rounding mode, and the GOTO program then prints a `#cpp_type` for it that master does not.

The `migrate_census.sh` total for `src/python-frontend` falls from 448 to 447, and the calls to `migrate_expr_back` from 256 to 255. Most of the gain is
in the loop of the power, which the script does not count.

Evidence, measured on `f42f26e33d`: the `--goto-functions-only` output of 284 `regression/python`, `numpy`, `humaneval`, `python-intensive`,
`python-contracts` and `python-coverage` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 15 of them print no
function. 125 reach a changed line of `complex_handler.cpp`, and together they reach every one. One value was then replaced by a wrong one at 30 places,
one at a time. A test changes result for 29, three of them (`-`, `*` and `//` of two ints in `complex()`) after `irep2_complex_int_promotion{,_fail}` was
added. The last is the exponent of a power above 16: no test changes result, but the GOTO program does.

Unit tests 1162/1162. The 125 tests pass under Bitwuzla or the solver their flags name, and 111 under Z3. The other 14 give no verdict there in 100 s
or run out of memory; their verification conditions are identical to master's. Not run: the full python and numpy labels, SV-COMP, an instrumented
coverage build of the whole tree.

`complex(a // b, 0)` with variables `a = 7` and `b = 2` has a real part of 3.5 instead of 3, on master too: `promote_int_arith_to_double` turns the
integer division into one of doubles.

## 289. Tuple and slice structs are built by one IREP2 helper (2027-01-01)

`divmod` built its result as a legacy struct at four places: the two folds, the run-time result, and the `(0, 0)` that stands in after a `TypeError`.
Six other places repeated the loop that migrates the members of a struct: a tuple literal, a literal cast to an annotated tuple, the shape of an array,
the result of `partition`, a slice object, and the pair that `np.linalg` returns. All ten now call the new `python_expr::build_struct()`. A unit test in
`irep2_type_roundtrip_test.cpp` compares it with the migrated legacy struct.

The `migrate_census.sh` total for `src/python-frontend` falls from 447 to 436.

The `KeyError` structs in `python-dict/` and the one in `exception_utils.cpp` stay legacy: their type is a class symbol, and this entry covers tuples
and slices only.

Evidence, measured on `f42f26e33d`: the `--goto-functions-only` output of 986 `regression/python`, `numpy`, `humaneval`, `python-intensive` and
`python-contracts` programs is identical to master's, apart from `__file__`, and `unpack` and `compvar` names. 55 of them print no assignment. 626 reach
one of the places, and they reach all ten. The first member was then replaced by a nondeterministic value at one place at a time. A test changes result
for nine. The tenth is the `(0, 0)` after the `TypeError`, which no program can read.

Measured on `03246759d0`: unit tests 1167/1167. Of 197 tests that reach a place, 195 pass under Bitwuzla or the solver their flags name, and
175 under Z3. Two are KNOWNBUG under both. The other 20, all of `np.linalg`, give no verdict under Z3 in 100 s. Their verification conditions are
identical to master's for 19; for `np_linalg_eig_dense_3x3_success` only the first 33 million lines were compared. Not run: the full python and numpy
labels, SV-COMP, an instrumented coverage build.

## 292. The slice of a `bytes`, string or numpy array is computed in IREP2 (2027-01-02)

The array branch of `handle_range_slice` resolves two bounds, the length of the result and the position each element is read from. Each step lowered
its result and the next one migrated it back. The branch now works in IREP2 and lowers the size of the result, the condition of the loop, the position
and the index of the final null character, once each. Four cases for the position, by the sign and the size of the step, are one expression. Entry 284
did the same for a list.

The `migrate_census.sh` total for `src/python-frontend` falls from 433 to 432, and the calls to `migrate_expr_back` and `migrate_type_back` from 256 to
255. Most of the gain is in the round trips inside the builders, which it does not count.

Evidence, measured on `73bed1a843`: the `--goto-functions-only` output of 1016 `regression/` Python programs with a slice, 627 of them in `numpy` and
346 in `python`, is identical to master's, apart from `__file__` and `unpack` names. 48 of them print no function. 58 reach the loop, and
together they execute every added line, measured with coverage of `list_access.cpp`. The code was then broken in 21 ways, one at a time. A test
changes result for 19, and for the last two, the clamp of a stop past the end and the length when the start is past the stop, after
`irep2_bytes_slice_runtime_stop{,_fail}` was added. Each hid the other in `b[i:]`.

The 60 tests pass under Bitwuzla, and 59 under Z3. The other, `consensus/compute_shuffled_index`, gives no verdict there in 100 s, on master either.
Of 1173 unit tests, 1168 pass. The other five (integer storage types) fail on master too. Not run: the full python and numpy labels, SV-COMP, an
instrumented coverage build of the whole tree.

## 291. The choice of a tuple element by a run-time index is built in IREP2 (2027-01-01)

`t[i]` with a run-time `i` becomes a chain of conditionals, one for each element. The chain was lowered after every step and migrated back for the next,
so a tuple of n elements converted its first element n times. It is now built in IREP2 and lowered once.

A legacy branch handled elements whose types differ but pass `base_type_eq`, which ignores the length of an array: a tuple of `bytes` of different
lengths reaches it. The IREP2 chain gives the same GOTO program there, so the branch is removed. None of the programs below reached it;
`irep2_tuple_bytes_index{,_fail}` now do.

The `migrate_census.sh` total for `src/python-frontend` falls from 433 to 432, and the calls to `migrate_expr_back` and `migrate_type_back` from 256 to
255.

Evidence, measured on `9dd4a88105`: of 792 `regression/python`, `numpy`, `humaneval`, `python-intensive`, `python-contracts`, `python-coverage` and
`quixbugs` programs selected for a tuple or a membership test, 40 reach the chain. Their `--goto-functions-only` output is identical to master's,
apart from `__file__`, and `unpack` and `compvar` names. The index, the position and the first and the chosen element were then replaced by wrong
ones, one at a time. A test changes result for all four.

The 42 tests pass under Bitwuzla or the solver their flags name, and under Z3. Of 1173 unit tests, 1168 pass. The other five (integer
storage types) fail on master too. Not run: the full python and numpy labels, SV-COMP,
an instrumented coverage build.

A tuple of `bytes` of different lengths gives wrong verdicts, on master too: with `t = (b"ab", b"cde", b"f")`, `t[i][0] != 99` is proved for `i == 1`,
where the byte is 99. The GOTO program casts the address of the longer element to an array instead of reading it.

## 290. Chains of conditions are folded in IREP2 (2027-01-01)

Four loops folded a list of conditions into nested `and` or `or` nodes by hand: the operands of a boolean operator, a chained comparison, and the `if`
clauses of a dict comprehension (two places). Three others, a tagged value looked up in a literal, `startswith` and `endswith` with a tuple, and the
check that `decode()` reads ASCII, lowered the chain and migrated it back for every operand. All seven now call the new overloads of
`python_expr::build_and()` and `build_or()` that take a list, and lower the chain once. The search of a constant string in an array of characters also
lowered each step; it is now built in IREP2. A unit test compares the overloads with the nested binary builders.

The `migrate_census.sh` total for `src/python-frontend` falls from 433 to 430. Most of the gain is in the round trips inside the builders, which it does
not count.

`handle_comprehension` folds the clauses of a list comprehension the same way, but the preprocessor lowers a filter before it gets there, and none of
the programs below reaches it. It is unchanged, and a candidate for removal.

Evidence, measured on `4ba53c7fcf`: the `--goto-functions-only` output of 1067 `regression/python`, `numpy`, `humaneval`, `python-intensive`,
`python-contracts` and `python-coverage` programs is identical to master's, apart from `__file__`, and `unpack`, `compvar` and `__defaultdict_key_tmp`
names. 552 of them reach a changed place, and together they reach every one. One operand was then dropped from the chain at 11 places, one at a time. A
test changes result for all of them, three after `irep2_dictcomp_two_filters{,_fail}` (a filter of two clauses, and one over a `range`) and
`irep2_decode_last_byte{,_fail}` were added.

Of 1174 unit tests, 1169 pass. The other five (`the scalar type tests name exactly one Python type` and four of `element_type_registry_test`) fail on
master too. Of 122 tests that reach a changed place, 117 pass under Bitwuzla or the solver their flags name, and 117 under Z3. Three `--ir-ieee` tests
fail on master too with the Z3 4.8.12 used here, and two under each solver give no verdict in 100 s, on master either. Not run: the full python and numpy
labels, SV-COMP, an instrumented coverage build.

## 293. Floor division and modulo of integers are built in IREP2 (2027-01-02)

Python floors `a // b` and C truncates it, so `handle_floor_division` and `handle_int_modulo` correct the C result when the remainder is not zero and
the signs differ. Each built that in about ten steps, and every step lowered its result for the next to migrate back. One function,
`floor_truncated`, now builds both in IREP2 and lowers the result once. Two local copies of shared builders are gone as well: the C math calls use
`python_expr::build_call_expr()`, and `math.dist` uses `build_member()`.

The `migrate_census.sh` total for `src/python-frontend` falls from 428 to 427. The gain is in the round trips inside the builders, which it does not
count.

`reconcile_operand` casts an operand to the width of the result. In 1621 programs that use `//`, `%`, a power or a `math` function it never changed an
operand, as `build_binary_expression` has already reconciled them. It is kept, and a candidate for removal once that is proved.

Evidence, measured on `9f26b97def`: 1112 of those programs reach a changed place, 647 of them the floor division or the modulo. Their
`--goto-functions-only` output is identical to master's, apart from `__file__`. 15 of them print no assignment. One value of `floor_truncated` was then
replaced by a wrong one at 11 places, one at a time. A test changes result for all of them, so no test was added.

Of 584 tests that reach a changed place, 572 pass under Bitwuzla or the solver their flags name, and 558 under Z3. The same 12 fail under both on
master too: 11 `--ir-ieee` tests and `github_9324_rebound_refused`. The other 14 give no verdict under Z3 in 60 s, on master either. Of 1176 unit tests,
1171 pass; the other five (integer storage types) fail on master too. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage
build.

## 294. The bounds of a power are built in IREP2 (2027-01-02)

`math.pow` and `numpy.power` of run-time numbers return a value that an assumption bounds. `bounded_math.cpp` built that assumption as a legacy
expression. Each test for an integral number, each exponent of two and each exact product was built in IREP2, lowered, and migrated again with the
next step, so the product for an exponent of 8 was migrated at every factor. `bounded_math::power` and the functions it calls now work in IREP2, and
each condition and the result are lowered once. `gamma` and `lgamma` share the tests for an integral number, so the assumption on their value moves
too. `hypot`, `atan2` and the functions of one argument stay legacy.

The `migrate_census.sh` total for `src/python-frontend` stays at 427. The gain is in the round trips inside the helpers, which it does not count.

Evidence, measured on `4d2009a6ee`: the `--goto-functions-only` output of 146 `regression/` Python programs that name a power or `gamma`, or use `**`
with numpy, is identical to master's, apart from `__file__` and `unpack` names. 38 of them contain a bounded value. One value was then replaced by a
wrong one at 49 places, one at a time. A test changes result for all of them, after `irep2_pow_special_values{,_fail}`,
`irep2_pow_literal_exponent{,_fail}`, `irep2_pow_overflow_bound{,_fail}` and `irep2_gamma_underflow{,_fail}` were added. Together with
`math_gamma_*_success` they execute every added line.

Of the 138 programs that were there before, 135 pass as tests under Bitwuzla or the solver their flags name, and 128 under Z3. Two under each need
cvc5, which was not built. The other one and eight give no verdict in 100 s or run out of memory, on master either. The eight new tests pass under
both. Of 1176 unit tests, 1171 pass; the other five (integer storage types) fail on master too. These counts were measured on `cabfd20242`. Not run:
the full python and numpy labels, SV-COMP, an instrumented coverage build of the whole tree.

## 295. The bounds of the other math functions are built in IREP2 (2027-01-02)

§294 left `hypot`, `atan2`, the functions of one argument, and `isnan`, `isinf` and `isfinite` in `bounded_math.cpp` as legacy expressions. Each test
for NaN, an infinity, a sign or a magnitude was built in IREP2 and lowered, and the result was migrated again with the next one. They now work in
IREP2. Arguments are migrated where they are read, and a condition or a result is lowered where it becomes a statement or leaves the class. The two
functions that declared and called a `__builtin_bounded_*` function are now one. `is_nan`, `sign_bit`, `number` and `ieee_op` stay legacy, because
`numpy_random.cpp` and `numpy_call_expr.cpp` use them.

`migrate_census.sh src/python-frontend` goes from 427 to 422, and from 10 to 5 for the file.

Evidence, measured on `d65a84ca9`: the `--goto-functions-only` output of 680 `regression/` Python programs that name one of these functions, or a
numpy distribution or norm, is identical to master's, apart from temporary paths and `unpack` names, which hold an address. 255 of them contain a
value this file bounds or reads once. One value or condition was then replaced by a wrong one at 101 places, one at a time. A test changes result for
100 of them, after the tests in `regression/COV_TESTS.d/irep2_bounded_math` were added. The other replaces the 1.0 that stands in for an argument of
`gamma` whose result is not used. Those tests, with the ones of §294, execute every added line.

Of the 255 programs and the 16 new tests, all pass as tests under Bitwuzla or the solver their flags name. Under Z3, 261 pass in 60 s and
five more in 240 s. The other five (`math_hypot_nary_fail`, `numpy_math_keyword_parity_success`, `github_10552_half_power`, `math_pow_domain_fail`,
`math_pow_exact_runtime_edge`) give no verdict in 240 s, nor in 60 s on master. Of 1176 unit tests, 1171 pass; the other five (integer storage types)
fail on master too. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build of the whole tree.

## 296. The length and the elements of a run-time range are built in IREP2 (2027-01-02)

`range()` with a bound or step known only at run time becomes a list whose length is computed from them. With a step, that took 17 nodes, almost all
lowered and migrated again for the next. `python_list::handle_symbolic_range` and `range_count` now work in IREP2 and lower the length once. The
elements that `list(range(...))` writes are also built in IREP2, and lowered once each.

`set_list_symbolic_size` is gone. It looked up the `size` member of the list model by hand, with an early return for a list that is no pointer, no
struct or has no such member. Its one caller always passes the result of `create_list()`, a pointer to `__ESBMC_PyListObj`, so the caller uses
`build_deref_member()`, as the rest of the frontend does.

The `migrate_census.sh` count stays at 4 for the file. The gain is in the round trips inside the builders, which it does not count.

Evidence, measured on `d65a84ca90`: the `--goto-functions-only` output of 457 `regression/` Python programs that call `range` with an argument that is
not a literal, or `full`, is identical to master's, apart from temporary paths and the names of temporaries. 33 of them reach a changed place. One value or
condition was then replaced by a wrong one at 17 places, one at a time. A test changes result for all of them, the clamp of a range that runs
backwards with a positive step after `irep2_range_backwards{,_fail}` were added.

Measured on `f73be9c1a6`: the 33 tests and the new pair pass under Bitwuzla and Z3. Of 419 other tests from the 457 programs, all pass under Bitwuzla
or the solver their flags name, two of them (`quixbugs/shortest_path_lengths{,_fail}`) in more than 30 s, on master too; they were not run under Z3.
Of 1177 unit tests, 1176 pass; `pop-site memo` fails on master too (fixed by #14792). Not run: the full python and numpy labels, SV-COMP, an instrumented coverage
build.

## 297. Integer powers and the remainder of `divmod` are built in IREP2 (2027-01-02)

`x ** n` for an integer `x` and a constant `n` is a tree of products. `build_power_expression` built it from legacy `*` nodes; it now works in IREP2
and lowers the tree once. For integers, `divmod` builds its remainder and its test for a zero divisor with the shared builders, and asks for a bool
operand through `probe()`, as the rest of `python_math.cpp` does.

The fallback for a power without a factor is gone. The function returns early for the exponents 0 and 1, and any other exponent has a bit set, so the
loop always finds a factor.

`migrate_census.sh` goes from 7 to 6 for the file and from 422 to 421 for `src/python-frontend`.

Still legacy: `math.dist` of two tuples. An IREP2 cast lowers with an explicit rounding mode, which the legacy cast of an integer coordinate does not
have, so the `--goto-functions-only` output gains a `#cpp_type` line for each. No existing test shows this.

Evidence, measured on `c359652897`: the `--goto-functions-only` output of 517 `regression/` Python programs that use `**`, `pow`, `dist` or `divmod` is
identical to master's, apart from `__file__`, `unpack` names and the names of temporary files. 76 of them reach a changed place, and together they execute
every changed line. One value or condition was then replaced by a wrong one at 9 places, one at a time. An existing test changes result for all of them,
so no test was added.

The 76 pass as tests under Bitwuzla or the solver their flags name, and 75 under Z3. The other, `power14`, runs out of memory under Z3 on master too.
All 1177 unit tests pass. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build of the whole tree.

## 298. The type checks on dynamically typed values are built in IREP2 (2027-01-02)

A name that holds a number on one path and a str on another is a struct with a `type_id`. Operators, `isinstance` and a divisor of zero test that
member. Each comparison of it was lowered and migrated again for the next `and` or `or`, and `operands_type_ok` joins up to ten of them.
`type_handler::tagged_scalar_type_matches` and `tagged_scalar_is_number` now take and return IREP2, as do the checks in `dynamic_type_handler.cpp`
that use them, and a condition is lowered once, where it becomes a statement or an argument. The new `tagged_scalar_has_type` compares a `type_id`
with that of one type; it also replaces a copy of that comparison in `list_query.cpp`.

`migrate_census.sh` stays at 421 for `src/python-frontend`. The gain is in the round trips inside the builders, which it does not count.

Still legacy: the calls of the `scalar.c` helpers, `len()`, `int()` and `float()` of such a value, and the refusal of a float operand.

Evidence, measured on `9982eccd9d`: 408 of the `regression/` Python programs tried reach a changed place. Their `--goto-functions-only` output, and that
of the new tests, is identical to master's, apart from `__file__`. Ten of the first 414 print no assignment. One value or condition was then replaced by
a wrong one at 40 places, one at a time. A test changes result for 39 of them, 14 after the 18 tests in
`regression/COV_TESTS.d/irep2_tagged_type_checks` were added. The other makes the check that a list element read as a number holds one
(`check_mixed_element`) always pass; no program was found where that check fails.

The 408 tests and the 18 new ones pass under Bitwuzla or the solver their flags name. Under Z3, 403 pass in 60 s and two more in 100 s. The other 21
give no verdict in 60 s, on master either. All 1177 unit tests pass. Not run: the full python and numpy labels, SV-COMP, an instrumented coverage
build.

## 299. Index bounds checks are built in IREP2 (2027-01-02)

An index counts from the end when it is negative, and raises `IndexError` when it is still outside. The checks for a str, a str parameter, a bytes
parameter, a numpy view and `list.pop()` lowered every comparison and migrated it again for the next node. They are now built in IREP2 and lowered once.
`python_expr::build_out_of_range2` holds the test for all of them, and for the list, tuple and column checks that already had a copy of it.
`wrap_negative_index` replaces three copies of the statement that adds the length, and `emit_guarded_raise` replaces six hand-written guards.

`migrate_census.sh` stays at 421 for `src/python-frontend`. `list_access.cpp` calls `migrate_expr_back` at 23 places instead of 25.

Still legacy: the index of a dynamically typed str (`try_index_tagged_str`), which is the next such site, and the statement that wraps the index of a
bytes parameter. Its assignment has no location, and the shared helper would give it one.

Evidence, measured on `a247da84be`: 526 of 854 `regression/` Python programs tried contain such a check. Their `--goto-functions-only` output is
identical to master's, apart from `__file__`, `unpack` names and temporary paths. One value or condition was then replaced by a wrong one at 45 places,
one at a time. With the 17 tests in `regression/COV_TESTS.d/irep2_index_bounds`, a test changes result for 44 of them. The other lets
`pop(0)` of an empty list pass the range check, but the guard before it has already raised.

Of the 526 programs, 525 pass as tests under Bitwuzla or the solver their flags name, and 511 under Z3 in 100 s. `string-symbolic-7` is a `FUTURE` test
that fails on master too. The other 14 give no verdict under Z3 in 100 s, on master either. The 17 new tests pass under both. All 1179 unit tests pass.
Not run: the full python and numpy labels, SV-COMP, an instrumented coverage build.
