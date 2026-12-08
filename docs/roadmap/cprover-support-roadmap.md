# CPROVER (CBMC) Support — Roadmap

**Status:** IN PROGRESS — see the status block below
**Branch:** merged to `master` — the reader and adapter live in `src/goto-programs/`
**Date:** 2026-06-10 (last re-measured against the corpus 2026-08-26; status reviewed 2026-10-01)
**Related:** PR #2443 (CPROVER migration compatibility), the `verify-rust-std` / Kani initiative

---

## Status at 2026-10-01 (`791ed8d1b8`)

The document is in two parts: the reader and adapter roadmap (§1–§8), and the
Kani support notes that follow ("Overview" onwards). Both are logs, so later
sections correct earlier ones. Where they disagree, these hold:

- **Reader and adapter.** §4.1 and §4.2 are done. §4.3's ">64-bit constants are
  wrong" was fixed by #5960. In §4.4, `r_ok`/`w_ok` are no longer an
  unconditionally-true placeholder: the real encoding landed and `r_ok_false`
  and `cbmc_w_ok_false` are CORE, expecting FAILED. `__CPROVER_OBJECT_SIZE` no
  longer hangs (#7410, #7417). §4.5 is audited with nothing left (#7427). §4.8's
  heading says the family audit is open; its text closes it (#7424).
- **Corpus.** `regression/goto-transcoder` holds 268 tests, all CORE. The
  acceptance criteria in §3 and §5 name `mul.goto`, `mul_contract.goto` and
  `hello-gb.goto`, which are not in the tree; the parity script lives in the
  external goto-transcoder repository.
- **Still open in the reader:** it accepts format version 6 only
  (`read_cbmc_goto_object.cpp`); `is_fresh` separation and the `contracts_*`
  helpers (§4.6); SIMD, `setjmp` and `va_start`, which are declined and
  pinned; and ESBMC's whole-array `==` reporting
  may-differ on equal arrays (§4.4), which has no issue.
- **Kani.** The 2026-08-26 sweep is the latest measurement: 76 crashes (44
  "rvalue reference to array", 20 silent segfaults, 12 solver errors), 155
  timeouts, and 3 mismatches, all `ptr::unique`. The earlier statements that
  the 3 mismatches were fixed by #6138, and the eight UMBRELLA sections'
  "BROKEN" headings, the priority matrix, the investigation order and the test
  notes after them, predate the 2026-07-14 reassessment and that sweep. Nothing
  newer has been measured, and no open issue carries the `cprover` label.
- #7407, #7411, #7415, #7416, #7419, #7420, #7421 and #7423 were merged into
  stacked branches; their content reached master through #7410 and #7417.

---

## 1. Goal

Let ESBMC **read a CBMC goto-binary directly** (`esbmc --binary prog.goto`) and verify
it with results consistent with CBMC's semantics — no external conversion step, no manual
library linking. This subsumes and replaces the out-of-process
[goto-transcoder](https://github.com/esbmc/goto-transcoder) (Rust) converter, which is the
current reference oracle.

Two driving consumers:

1. **`verify-rust-std` / Kani.** Kani emits CBMC goto-binaries for Rust proof harnesses;
   ESBMC verifies them as a second, independent engine.
2. **General CBMC interop.** Ingesting GOTO produced by `goto-cc` / `goto-instrument`.

"Fully support" = a CBMC binary that CBMC verifies (SUCCESS/FAIL) produces the **same
verdict** in ESBMC, for the C and Rust-derived subset exercised by the regression corpus.

---

## 2. Pipeline

```
  CBMC .goto (0x7f 'G' 'B' 'F', v6)
        │
        ▼
  read_cbmc_goto_object          parse_cbmc_goto: varint words, S/N/C irep refs,
  (src/goto-programs/            symbol + function tables -> intermediate structs
   read_cbmc_goto_object.cpp)              │
        ▼                                  ▼
  cbmc_adapter                   rewrite CBMC irep conventions -> ESBMC:
  (src/goto-programs/            fix_type / fix_expression / to_esbmc_irep,
   cbmc_adapter.cpp)             target renumbering, struct-tag cache
        │
        ▼
  symbolt::from_irep  +  convert(irept, goto_programt)   (existing ESBMC consumers)
        │
        ▼
  ┌─ ESBMC additions ───────────────────────────────┐   auto-synthesised in-process when a
  │ __ESBMC_main entry wrapper + CPROVER intrinsic   │   CBMC binary is detected
  │ bodies, via the C frontend on a boilerplate TU   │   (parseoptions/goto_program.cpp)
  └──────────────────────────────────────────────────┘
        │
        ▼
  goto_functionst  ──►  goto-program processing  ──►  symex / solver  ──►  verdict
```

Format detection is by magic header in `goto_binary_reader::read_goto_binary`
(`0x7f GBF` → CBMC path; `GBF` → native ESBMC path). The on-disk irep grammar is shared
heritage, so the CBMC reader is a near-clone of `irep_serializationt` differing only in the
word encoding (CBMC: 7-bit LEB128 varint; ESBMC: big-endian 32-bit), the header/version,
and the symbol/function table layout.

---

## 3. Current state (landed on `master`, originally `cbmc-goto-frontend`)

| Area | Status | Where |
|------|--------|-------|
| CBMC binary reader (varint, header v6, S/N/C refs, symbol/function tables) | ✅ | `src/goto-programs/read_cbmc_goto_object.{h,cpp}` |
| Adapter: `fix_type`, `fix_expression`, `to_esbmc_irep`, target renumbering, struct-tag cache | ✅ | `src/goto-programs/cbmc_adapter.{h,cpp}` |
| Format auto-detect dispatch | ✅ | `src/goto-programs/goto_binary_reader.cpp` |
| Auto-link ESBMC additions (in-process synthesis; `--no-cprover-additions` opt-out) | ✅ | `src/esbmc/parseoptions/goto_program.cpp`, `src/esbmc/options.cpp` |
| CPROVER irep → intrinsic-call migration (overflow_result, r_ok) | ✅ (PR #2443) | migration + `regression/goto-transcoder/` |
| Unit tests (varint/string/header, real v6 parse, load into context/goto_functions) | ✅ | `unit/goto-programs/read_cbmc_goto_object.test.cpp` |
| Parity harness vs goto-transcoder reference | ✅ | `goto-transcoder/scripts/esbmc_parity.sh` |
| CBMC→ESBMC instruction-type mapping table (§4.1, Phase 1) | ✅ (PR #5717) | `cbmc_adapter.{h,cpp}::map_cbmc_instruction_type` |
| Entry-point bridging: `__ESBMC_main` dispatches into `__CPROVER__start` (§4.2, Phase 1) | ✅ (PR #5719) | `parseoptions/goto_program.cpp::retarget_esbmc_main` |
| Pointer predicates: `pointer_offset` operand-wrap crash fix (§4.4, Phase 2) | ✅ (PR #5737) | `cbmc_adapter.cpp`, `migrate.cpp` |
| `r_ok`/`w_ok`/`rw_ok` given a real encoding — they migrated to literal `true`, so every assertion over them passed vacuously (an **unsound miss**: ESBMC proved `__CPROVER_r_ok(malloc(8), 16)`, which CBMC refutes) (§4.4, Phase 2) | ✅ (PR #7411) | `migrate.cpp` |
| Float-classification predicates: `isnan`/`isinf`/`isnormal` crash fix + verdict parity (ieee arith promotion, `sign`→`signbit(x)!=0` rewrite) (§4.4, Phase 2) | ✅ (PR #5741) | `cbmc_adapter.cpp` |
| Pointer subtype double-wrap fix (§4.3) — every local pointer DECL without an immediate initializer was silently downgraded to `void*` | ✅ (PR #5750) | `cbmc_adapter.cpp::fix_type` |
| Builtin-call rewrite for `malloc`/`sqrtf` FUNCTION_CALLs (§4.8, Phase 2) | ✅ (PR #5750) | `cbmc_adapter.cpp::fix_builtin_call` |
| Builtin-call rewrite for `alloca`/`__builtin_alloca` FUNCTION_CALLs → `side_effect("alloca")` (§4.8, Phase 2) | ✅ (PR #5793) | `cbmc_adapter.cpp::fix_builtin_call` |
| Builtin-call rewrite for `free` FUNCTION_CALLs → OTHER `free` codet (deallocation, use-after-free/double-free detection) (§4.8, Phase 2) | ✅ (PR #5792) | `cbmc_adapter.cpp::fix_builtin_call` |
| Builtin-call rewrite for `fabs`/`fabsf`/`fabsl` FUNCTION_CALLs → `abs` expr (§4.8, Phase 2) | ✅ (PR #5789) | `cbmc_adapter.cpp::fix_builtin_call` |
| Libm body bridge: `ceil`/`floor`/`trunc`/`round` (+`f`/`l`) resolve to the operational-model bodies (§4.8, Phase 2) | ✅ (PR #5814) | `parseoptions/goto_program.cpp::link_cbmc_libm_bodies` |
| Libm body bridge extended to `copysign`/`fmin`/`fmax`/`fdim` (+`f`/`l`) (§4.8, Phase 2) | ✅ (PR #5815) | `parseoptions/goto_program.cpp::link_cbmc_libm_bodies` |
| Libm body bridge extended to `modf`/`modff`/`modfl` (integer/fractional split via pointer out-param) (§4.8, Phase 2) | ✅ (PR #6039) | `parseoptions/goto_program.cpp::link_cbmc_libm_bodies` |
| Libm body bridge extended to `rint`/`rintf`/`rintl` (round to nearest integer, ambient rounding mode) (§4.8, Phase 2) | ✅ (PR #6041) | `parseoptions/goto_program.cpp::link_cbmc_libm_bodies` |
| Body bridge generalised to libc: `strlen`/`strcmp`/`strncmp` string.h query functions (byte-loop bodies, need `--unwind`); `link_cbmc_libm_bodies` → `link_cbmc_libc_bodies` (§4.8, Phase 2) | ✅ (PR #6045) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Libc bridge extended to `strcpy`/`strncpy`/`strcat`/`strncat`/`strchr` string.h copy/search functions (write through dst ptr / return ptr) (§4.8, Phase 2) | ✅ (PR #6047) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Libc bridge extended to `strrchr` (reverse-scan search, returns ptr to last match / `NULL`; CBMC-modelled unlike `strstr`/`strspn`/`strcspn`/`strpbrk`/`memchr`) (§4.8, Phase 2) | ✅ (PR #6083) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Builtin-call rewrite for `realloc` FUNCTION_CALLs → `(ptr==NULL)?malloc:realloc` conditional (§4.8, Phase 2) | ✅ (PR #5794) | `cbmc_adapter.cpp::fix_builtin_call` |
| Builtin-call rewrite for `nearbyint`→`nearbyint` / `fma`→`ieee_fma` FUNCTION_CALLs (§4.8, Phase 2) | ✅ (PR #5796) | `cbmc_adapter.cpp::fix_builtin_call` |
| Tag-cache keyed by symbol name so **function-local** struct/union tags resolve (§4.3, Phase 3) | ✅ (PR #5925) | `cbmc_adapter.cpp::cbmc_adapt` |
| Type rewrite for `c_bit_field` (bitfield members) → underlying bv narrowed to the bitfield width + `#bitfield`/`subtype` (§4.3, Phase 3) | ✅ (PR #5924) | `cbmc_adapter.cpp::fix_type` |
| Operand-wrap for unary bit-builtins `popcount`/`bswap` (§4.4, Phase 2) | ✅ (PR #5910) | `cbmc_adapter.cpp::fix_expression` |
| Width-aware constant rewrite: ≤64-bit wide constants no longer truncated to 32 bits (§4.3, Phase 3) | ✅ (PR #5916) | `cbmc_adapter.cpp::hex_to_bin` |
| Expression rewrite for `ieee_float_notequal` → `notequal` (float `!=`; §4.4, Phase 2) | ✅ (PR #5909) | `cbmc_adapter.cpp::fix_expression` |
| Builtin-call rewrite for integer `abs`/`labs`/`llabs`/`imaxabs` (+`__builtin_`) → `abs` expr (§4.8, Phase 2) | ✅ (PR #5912) | `cbmc_adapter.cpp::fix_builtin_call` |
| Expression rewrite for `count_leading_zeros`/`count_trailing_zeros` (`__builtin_clz`/`ctz`) → popcount-based bit-count formula (§4.4, Phase 2) | ✅ (PR #5923) | `cbmc_adapter.cpp::fix_expression` |
| Overflow predicates `overflow-+`/`overflow--`/`overflow-*` (+ `/`/`mod`/`shl`/`unary-`) wrapped (`__builtin_{add,sub,mul}_overflow_p`) (§4.4, Phase 2) | ✅ (PR #5962) | `cbmc_adapter.cpp::fix_expression` |
| 128-bit float constant width: `long double`/`float128` hex value converted to a 128-bit binary string instead of mistaken for an already-binary 32-bit value (§4.3, Phase 3) | ✅ (PR #5960) | `cbmc_adapter.cpp::hex_to_bin`, `fix_expression` |
| Enum type reference `c_enum_tag` → bare `c_enum` so migrate yields a signed int (§4.3, Phase 3) | ✅ (PR #5959) | `cbmc_adapter.cpp::fix_type` |
| Quantifier predicates `forall`/`exists` (`__CPROVER_forall`/`__CPROVER_exists`) + `=>` implication wrapped; bound-var `tuple` unwrapped; goto_check skips quantifier bodies (§4.4, Phase 2) | ✅ (PR #5957) | `cbmc_adapter.cpp::fix_expression`, `goto_check.cpp::check_rec` |
| Rotate expressions `rol`/`ror` (`__builtin_rotateleft`/`rotateright`) → `(x << d) \| (x >> (W − d))` with `d = n mod W` (§4.4, Phase 2) | ✅ (PR #5979) | `cbmc_adapter.cpp::fix_expression` |
| Builtin-call retarget for `memcpy`/`memset`/`memmove` FUNCTION_CALLs → ESBMC's `c:@F@__ESBMC_*` memory intrinsics (CBMC's ARRAY_COPY/REPLACE/SET body is unexecutable in ESBMC symex); `__*_impl` byte-loop fallbacks linked via the additions (§4.8, Phase 2) | ✅ (PR #5978) | `cbmc_adapter.cpp::fix_builtin_call`, `parseoptions/goto_program.cpp` |
| Builtin-call retarget for `memcmp` FUNCTION_CALLs → `c:@F@__ESBMC_memcmp` intrinsic (CBMC's bodyless external returns nondet); `__memcmp_impl` byte-loop fallback linked via the additions (§4.8, Phase 2) | ✅ (PR #6042) | `cbmc_adapter.cpp::fix_builtin_call`, `parseoptions/goto_program.cpp` |
| Builtin-call rewrite for `__builtin_nan`/`__builtin_nanf` FUNCTION_CALLs → `ieee_div(0.0, 0.0)` (quiet NaN, mirroring CBMC's own `floatbv_div(0,0,rm)` body); `nanl` left bodyless for parity (§4.8, Phase 2) | ✅ (PR #5975) | `cbmc_adapter.cpp::fix_builtin_call` |
| Find-first-set builtin `find_first_set` (`__builtin_ffs`/`ffsl`/`ffsll`) → `(x==0)?0:popcount(~x&(x-1))+1` (§4.4, Phase 2) | ✅ (PR #5974) | `cbmc_adapter.cpp::fix_expression` |
| Builtin-call rewrite for `__builtin_huge_val{,f,l}`/`__builtin_inf{,f,l}` FUNCTION_CALLs → +∞ floatbv constant (sign 0, exponent all ones, mantissa 0), width-generic incl. 128-bit long double (§4.8, Phase 2) | ✅ (PR #5982) | `cbmc_adapter.cpp::fix_builtin_call` |
| Bit-reversal expression `bitreverse` (`__builtin_bitreverse{8,16,32,64}`) → SWAR reversal via `bitand`/`shl`/`lshr`/`bitor` (§4.4, Phase 2) | ✅ (PR #5980) | `cbmc_adapter.cpp::fix_expression` |
| `_Complex` support: `complex` type → subtype form; constructor/`complex_real`/`complex_imag`/real→complex `typecast`/`+ - * /`/`unary-` lowered to the native component-wise forms (§4.3 type + §4.4 exprs, Phases 2–3) | ✅ (PR #6116) | `cbmc_adapter.cpp::fix_type`, `fix_expression` |
| Libc body bridge extended to `<ctype.h>` classifiers/case-mappers `isalnum`/`isalpha`/`isblank`/`iscntrl`/`isdigit`/`isgraph`/`islower`/`isprint`/`ispunct`/`isspace`/`isupper`/`isxdigit`/`tolower`/`toupper` (bodyless externals → ESBMC's ASCII operational-model bodies) (§4.8, Phase 2) | ✅ (PR #6157) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Libc body bridge extended to `<stdlib.h>` string-to-integer parsers `atoi`/`atol`/`strtol` (byte-loop bodies, need `--unwind`; `atoll`/`strtoll` left bodyless — CBMC does not model them) (§4.8, Phase 2) | ✅ (PR #6158) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Libc body bridge extended to `calloc` (overflow → NULL, honours `--force-malloc-success`/`--malloc-zero-is-null`; the zero fill is a byte loop, so a symbolic size needs `--unwind`) (§4.8, Phase 2) | ✅ (PR #10987) | `parseoptions/goto_program.cpp::link_cbmc_libc_bodies` |
| Computed `goto` (GNU labels-as-values): `address_of(label)` → unique `(void *)K` constant so CBMC's lowered label-address equality chain resolves (§4.4, Phase 2) | ✅ (PR #6161) | `cbmc_adapter.cpp::fix_expression` |
| `__CPROVER_havoc_object`: `HAVOC_OBJECT &obj` → `ASSIGN obj := side_effect("nondet")` over the whole containing object; a pointer *value* operand is still declined (§4.4, Phase 2) | ✅ (PR #6830) | `cbmc_adapter.cpp::rewrite_havoc_object` |
| `__CPROVER_array_set`: `ARRAY_SET &arr[0] v` → `ASSIGN arr := array_of((elem)v)` when the array is a whole object; member arrays / non-zero offsets / heap pointers still declined (§4.4, Phase 2) | ✅ (PR #6833) | `cbmc_adapter.cpp::rewrite_array_set_fill` |
| `__CPROVER_array_set` through a pointer: a byte fill from the pointer to the end of its object, when the pointer is to bytes or the fill is zero; the fill is a byte loop, so a symbolic extent needs `--unwind` (§4.4) | ✅ (PR #11450) | `cbmc_adapter.cpp::rewrite_array_set_call` |
| `__CPROVER_array_copy` / `__CPROVER_array_replace`: `ARRAY_COPY dst src` → `ASSIGN dst := src` for same-extent whole-object arrays; mismatched extents declined (§4.4, Phase 2) | ✅ (PR #6834) | `cbmc_adapter.cpp::rewrite_array_copy` |
| `__CPROVER_array_equal`: `ARRAY_EQUAL lhs rhs result` → `ASSIGN result := lhs[i] == rhs[i] && …` elementwise, because ESBMC's whole-array `==` reports may-differ on equal arrays (§4.4, Phase 2) | ✅ (PR #6836) | `cbmc_adapter.cpp::rewrite_array_equal` |
| Contracts `requires` bridge: `__CPROVER_enforce_requires_is_fresh(&p, n, map)` -> `__cbmc_is_fresh_impl(&p, n)` in the additions, which allocates and writes through; closes a FAILED-vs-SUCCESSFUL false alarm. Separation map dropped (§4.6, Phase 4) | ✅ (PR #7405) | `cbmc_adapter.cpp::fix_builtin_call`, `parseoptions/goto_program.cpp::synthesize_cprover_additions` |
| Fatal-signal reporting on by default: a SIGSEGV/SIGBUS no longer leaves rc=139 as its only trace, and an alternate signal stack keeps a stack-exhaustion fault reportable (corpus sweep ranked item 3) | ✅ (PR #7404) | `util/base/signal_catcher.cpp::install_fatal_signal_reporter` |

**Verified today:** every pre-built CBMC binary in the corpus loads to a goto program
**byte-identical** to the goto-transcoder reference (6/7; the 7th, `mul_contract.goto`, is
rejected identically by both — see §4.3). `esbmc --binary hello-gb.goto` verifies end to
end with no manual library step.

---

## 4. Known gaps

These are the items between "loads and trivially verifies" and "fully supports CPROVER".

### 4.1 Instruction-type fidelity (Phase 1) — ✅ DONE (PR #5717)
ESBMC and CBMC share the `goto_program_instruction_typet` heritage, so values **0–18
agree** (`OTHER=4`, `SKIP=5`, `ATOMIC_BEGIN=10`, `ASSIGN=13`, `FUNCTION_CALL=16`,
`THROW=17`, `CATCH=18`). They **diverge at 19**: CBMC `INCOMPLETE_GOTO` vs ESBMC
`THROW_DECL`. Resolved by `cbmc_adapter.cpp::map_cbmc_instruction_type()`, an explicit,
auditable table: identity for shared kinds, a named diagnostic for `START_THREAD`/
`END_THREAD` (ESBMC models concurrency as intrinsic calls) and `INCOMPLETE_GOTO`. Pinned
by a unit test mapping every shared kind to its ESBMC enumerator.

### 4.2 Entry-point bridging (Phase 1) — ✅ DONE (PR #5719)
CBMC's entry is `__CPROVER__start`; ESBMC's symex looks for `__ESBMC_main`. Previously the
auto-synthesised additions provided an `__ESBMC_main` that called the *boilerplate*
`c:@F@main`, not the CBMC program's `main`/harness — verification ran over an effectively
empty program and could report a spurious SUCCESSFUL. Resolved by
`retarget_esbmc_main()` in `parseoptions/goto_program.cpp`: an explicit `--function` wins,
otherwise a CBMC binary dispatches into `__CPROVER__start`. Regression-tested with real
CBMC 6.8.0 binaries (`cbmc_entry_bridge`, `cbmc_entry_bridge_fail`) — the failing-assert
case is the load-bearing guard, since without bridging it would spuriously report
SUCCESSFUL. **`--function` harness selection — ✅ fixed (PR #5816).** Previously
`--function myharness` aborted with `main symbol 'myharness' not found`: the harness names a
function in the loaded CBMC binary, but `synthesize_cprover_additions` left `config.main` (set
from `--function` by `config.cpp`) in place while compiling the boilerplate TU, so the
boilerplate's own entry-point synthesis (`clang_c_main`) looked for the harness *there* and
failed. Fixed by neutralising `config.main` for the boilerplate compile (mirroring the existing
`cmdline.args` save/restore); the `create_goto_program` retarget then applies `--function` to
the loaded binary. Verdict parity with CBMC tested both ways (`cbmc_harness`,
`cbmc_harness_fail`) — the passing-harness case has a `main` with `assert(0)` to prove the
harness, not `main`, is the entry. This unblocks the `verify-rust-std`/Kani flow, which selects
proof harnesses by name.

### 4.3 Type system: anonymous structs and wide constants (Phase 3)

**Anonymous struct/union members — ✅ fixed (no grammar parser needed).** The problem was
never that ESBMC lacks a parser for CBMC's anonymous-aggregate tag-name grammar
(`tag-#anon#ST[...]`) — CBMC **serialises the anonymous aggregate's full layout as an ordinary
type symbol**, so it resolves through the adapter's existing tag cache like any named
struct/union. The real fault was **ordering**: CBMC emits an anonymous aggregate's type symbol
*after* the struct that contains it (the aggregate tag encodes the container's own layout), so
the first fix pass reached the container's anonymous member before that symbol was cached. A
not-yet-seen *named* tag survives this — `fix_type` leaves it unresolved and the re-check pass
in `adapt_cbmc_to_esbmc` (which runs with the full cache) resolves it — but an anonymous tag
took a separate path in `expand_anon_struct` that `abort()`ed on the cache miss. Fixed by making
`expand_anon_struct` a no-op: an unresolved anonymous tag now defers to the same re-check pass as
a named one. Because the definition comes from CBMC's own serialised symbol (not a reconstruction
from the tag name), it is byte-identical to the type the reader builds for the same member inside
an instruction — which `with2t::assert_type_compat_for_with` compares by value, the check an
earlier tag-name-parser attempt kept tripping. Verdict parity with CBMC, dual-solver
(Bitwuzla + Z3), across union/array overlays, a doubly-nested anonymous struct-in-union-in-struct,
an anonymous union with a **pointer** member, an array-of-struct union arm, and a function-local
anonymous aggregate (`cbmc_anon_struct` SUCCESSFUL / `cbmc_anon_struct_fail` FAILED on a wrong
overlay value). The tag-name grammar and the reason a from-scratch parser is unsound are
recorded in the git history of the reverted attempt.

Separately, the hex→binary constant rewrite goes through `uint64_t`, so constants wider than 64
bits (e.g. 128-bit) are wrong.
**Prior graceful-decline (PR #6160), now superseded.** Before the resolution fix above,
`expand_anon_struct` was made to `throw` a clean error instead of `abort()`ing on an
anonymous-aggregate tag it could not resolve (PR #6160, §4.7 malformed-input recovery). That
was replaced here by actually resolving the tag; its `cbmc_anon_aggregate` fixture (the
`tag-#anon#UN[SYM#0={ST[S32'a'|S32'b']}'$anon0'|ARR2{S32}'arr']` nested union) now verifies
**SUCCESSFUL** rather than erroring, and its `test.desc` is updated accordingly.

**Reproducible locally with `goto-cc` (grammar characterised).** Contrary to the earlier
assumption that this needed the Kani/contracts corpus, plain C nested anonymous aggregates
compiled with `goto-cc` reach the adapter as name-encoded tags. Samples:
`UN[S8'c'|S16'h'|U32'u']` (flat scalars — CBMC actually inlines these, so they already work),
`UN[*{S32}'p'|S64'v']` (pointer member), `UN[F64'd'|S64'l']`,
`ST[SYM#0={ST[S32'a']}'$anon0'|S32'b']` (nested struct),
`UN[SYM#0={ST[...]}'$anon0'|ARR2{S32}'arr']` (union of nested-struct + array). Grammar:
`agg := ('ST'|'UN') '[' member ('|' member)* ']'`; `member := type "'" name "'"`;
`type := 'S'N | 'U'N | 'F'N | '*' '{' type '}' | "ARR" N '{' type '}' | agg |
"SYM" '#' N '=' '{' type '}'`. **The hard part, and why a naive parser is unsound:**
`with2t::assert_type_compat_for_with` (`irep2_expr.cpp`) compares the aggregate member type
*by value* against the type the reader independently builds for the same member inside an
instruction — so a synthesised `array2t` must reproduce CBMC's exact array-**size** constant
(type and value), and a synthesised nested `struct2t`/`union2t` its exact **tag**, or symex
aborts on a `with`. A trial parser that synthesised these from the name string produced
`array2t`/`struct2t` values that did not match the instruction side (a 2-member scalar union
tripped the `with` assert where a 3-member one happened to pass), confirming the full fix must
mirror the reader's type construction, not invent its own. Deferred as its own task.

**Recursive struct/union types (linked lists) — ✅ fixed.** A plain linked-list program —
`struct node { int value; struct node *next; }` with `a.next->next` read through a
dereference — **overflowed the stack** (segfault in `type2t::cmp`): the adapter's tag
inlining produced *inconsistent spellings* of the recursive type. The definition pass cached
`tag-node` with its self-reference still raw, then the re-check pass inlined it once,
leaving the symbol table with a once-unrolled definition while instruction-level types were
depth-1 — symbol-following type comparisons between two differently-unrolled recursive types
never align. Fixed by making every spelling the shape ESBMC's native frontends produce:
(1) a struct/union tag **under a pointer** always becomes a `"symbol"` back-reference
instead of being inlined (C recursion necessarily passes through a pointer, and
value-position tags cannot be recursive, so inlining stays for value positions); handled for
both pointee spellings — the raw positional sub and the already-moved `subtype` named-sub —
so **mutually-recursive** definitions, which resolve only on the re-check pass with the full
cache, are covered too; (2) a type symbol's own definition is fixed with the expansion stack
seeded with its own tag identity (`fix_type_symbol_definition`), so a self-reference can
never unroll into its own definition. Anonymous tags (`tag-#anon#…`) keep the inline path —
they have no symbol-table entry to reference and cannot be recursive. Without consistent
spellings the failure mode after de-unrolling was a false
`dereference failure: Object accessed with incompatible base type` (pointer vs pointer) from
`dereference_type_compare`'s exact-equality check. Verdict parity with CBMC, dual-solver
(Bitwuzla + Z3), across a linked list (member reads through one and two dereferences,
pointer-member `== 0`) and a mutually-recursive pair (`a_t`/`b_t` cross-pointer cycle,
`ma.b->a->x`, pointer identity `mb.a->b == &mb`): `cbmc_recursive_struct` SUCCESSFUL and
`cbmc_recursive_struct_fail` (wrong list value) FAILED. Found while attempting the
UMBRELLA-#1 `cbmc_transmute` fixtures — the recursive-aggregate shape #6049 fixed at *load*
time crashed again at *symex* time.

**Function-local struct/union tags — ✅ fixed.** A `struct_tag`/`union_tag` reference
resolves to its definition by the type symbol's *name*, which CBMC scope-qualifies:
`tag-S` at file scope but `main::1::tag-S` for a struct declared inside a function body. The
adapter's tag cache was keyed `"tag-" + base_name`, which only matched the file-scope form,
so **any function-local struct or union** went unresolved and aborted with
`struct_tag/union_tag should have been resolved`. Fixed by keying the cache on the symbol
*name* (`type_cache[sym.name]`), which equals the reference identifier at every scope and is
byte-identical to the old key at file scope (`name == "tag-" + base_name` there). This also
correctly distinguishes same-named structs in different scopes (`struct S` with different
layouts in two functions get distinct `f::…::tag-S` / `main::…::tag-S` names). Verdict
parity with CBMC, dual-solver, across local struct/union, nested, pointer-to-local, array-of-
local, and two-scope-same-name cases (`cbmc_local_struct`, `cbmc_local_struct_fail`,
`cbmc_local_union`, `cbmc_local_struct_scopes`). (A function-local struct with a *bitfield*
member additionally needs the §4.3 `c_bit_field` fix to verify end-to-end.)

**Wide-constant truncation (≤64 bits) — ✅ fixed.** `fix_expression`'s constant rewrite
called `hex_to_bin32`, which — mirroring the Rust reference's `format!("{:032b}", …)` —
padded every converted constant to **32** bits regardless of the constant's own type width.
CBMC stores integer constant values as hex strings, so a 64-bit value like `-5000000000LL`
(hex `12A05F200`) was emitted as a ≤33-char binary string and then silently interpreted at
32 bits: `__CPROVER_assume(x == -5000000000LL); assert(x < 0)` returned a **false `FAILED`**
(x truncated to its unsigned low 32 bits, `+3589934592`) where CBMC says `SUCCESSFUL` — a
soundness divergence, worse than a crash. Fixed by making the helper width-aware
(`hex_to_bin(val, width)`, `width` read from the constant's own `signedbv`/`unsignedbv`
type) so the binary string matches the type width. Surgical: the `!= 32` guard that passes
through already-binary 32-char strings is unchanged, and 32-bit constants still pad to 32
(byte-identical to before); only wider types change. Because the byte-identical goto-transcoder
parity reference shares the same 32-bit bug, this fix **intentionally diverges** from that
reference on wide constants — CBMC-**verdict** parity (roadmap §6, the end-state oracle) is the
correctness signal here, and the full `goto-transcoder` verdict suite still passes. Tests
`cbmc_wide_const` (the soundness repro), `cbmc_wide_const_fail`, `cbmc_wide_uconst`, dual-solver.

**128-bit float constants (`long double`/`float128`) — ✅ fixed.** A second, subtler collision
with the same 32-bit heuristic. `fix_expression`'s constant rewrite skipped conversion whenever
the value string was **exactly 32 chars** (`if (val.size() != 32)`), on the assumption that a
32-char value is an already-binary 32-bit string. But CBMC stores *every* constant — integer and
floating-point — as **hex**, and a 128-bit `long double`/`_Float128` value is stored as exactly
**32 hex chars** (e.g. `1.5L` → `3FFF8000000000000000000000000000`, IEEE binary128, `width=128`,
`f=112`). That value hit the 32-char guard, was left as raw hex, and `migrate`'s `ieee_floatt`
misdecoded it: `long double d=1.5L; assert(d>1.0L)` read `d` as ≈0 and returned a **false
`FAILED`** where CBMC says `SUCCESSFUL` (native ESBMC handles the same program correctly — the
bug was purely on the `--binary` path). Fixed by keying the guard on the constant's **own type
width** (`val.size() != width`) rather than a hardcoded 32: for every standard width the hex
length is strictly shorter than the bit width (w=32 → 1–5 chars, w=64 → 1–16, w=128 float → 32),
so the width test never mistakes hex for binary, and the 32-char float128 value is now converted.
`hex_to_bin` was extended past its `uint64_t` ceiling to expand >64-bit hex per digit (4 bits
each) instead of returning it unchanged. Byte-identical for ≤64-bit constants (same `std::stoull`
path); the full `goto-transcoder` verdict suite still passes. Tests `cbmc_long_double` (pins the
decoded value via `d==1.5L`, the `d>1.0L` soundness repro, and `d*2==3.0L`) and
`cbmc_long_double_fail`, dual-solver.

**Pointer subtype double-wrap — ✅ fixed.** Found while chasing an unrelated `malloc`
verdict mismatch (§4.8): `fix_type`'s `pointer` branch, unlike the near-identical `array`
branch three lines below it, wrapped the pointed-to type's positional sub in an
intermediate, id-less group irep before assigning it to `"subtype"`
(`self.add("subtype") = operands;` where `operands.get_sub() = self.get_sub();`, instead
of `self.add("subtype") = self.get_sub()[0];` the way `array` correctly does it).
`typet::subtype()` (`util/type.h`) is a direct `find("subtype")` with no unwrapping, so
`migrate_type` received the wrapper — an irep with no matching case — and silently fell
through to `void`. This affected **any local pointer declared without an initializer that
pins its type from elsewhere** (`int *p;` followed by a later assignment), which is common
enough that it was previously undiscovered simply because nothing had exercised a
`malloc`-then-typed-write pattern far enough to notice the pointer was void* the whole
time. Fixed by mirroring the `array` branch's direct assignment exactly.

**Bitfield type `c_bit_field` — ✅ fixed.** CBMC types a bitfield struct member as a
`c_bit_field` type — `{width: N; sub[0]: <underlying integer bv of width W>}` — which
`migrate_type` has no case for, so any struct with a bitfield member aborted with
`ERROR: c_bit_field`. ESBMC has no distinct bitfield type node: its native C frontend
(`clang_c_convert.cpp::get_bitfield_type`) represents `unsigned a:N` as the *underlying* bv
kind narrowed to width `N`, tagged `#bitfield`, carrying the full underlying type as its
`subtype`; `migrate_type` then yields an `N`-bit bv. `fix_type` now rewrites `c_bit_field`
into exactly that shape. The one subtlety is `_Bool a:1`: `migrate` reads a `#bitfield`
**bool** as an *unsigned* `N`-bit value (`get_uint_type`), but `fix_type` otherwise maps
CBMC's `c_bool` to `signedbv` — and a 1-bit *signed* bv reads value `1` back as `-1`, a
verdict divergence. The rewrite detects a bool underlying before that mapping and keeps the
result `bool`. Verdict parity with CBMC, dual-solver, across unsigned/signed fields,
width-truncation (`s.a = 9` in a 3-bit field ⇒ `1`), signed wrap (`int a:3`, `5 ⇒ -3`),
`_Bool:1`, and multi-field packing (`cbmc_bitfield`, `cbmc_bitfield_signed`,
`cbmc_bitfield_bool`, `cbmc_bitfield_fail`). Bitfield members of a struct **defined inside a
function body** were recorded here as tripping the pre-existing `struct_tag/union_tag should
have been resolved` gap. **Re-measured 2026-08-30: that is stale — they work.** Keying the tag
cache by symbol name (PR #5925) resolved function-local tags, and this case with it. A
function-local `struct { unsigned a : 3; unsigned b : 5; }` truncates `9` to `1` in agreement
with CBMC, and so does a function-local struct carrying an **anonymous** bitfield struct *and*
an anonymous union. Pinned as `cbmc_bitfield_local{,_fail}` and `cbmc_anon_local{,_fail}`, so
the claim is now held by tests rather than by a note.

**Enum type `c_enum_tag` — ✅ fixed.** CBMC references an enum type via a `c_enum_tag` node —
the tag counterpart of `c_enum`, exactly as `struct_tag`/`union_tag` reference `struct`/`union`.
`migrate_type` maps `c_enum`/`incomplete_c_enum` to a signed int (C99 6.7.2.2.3, "the type of
an enumeration is int") but has **no case for the tag**, so *any* enum-typed object — an enum
variable, an enum struct member, an enum function parameter — aborted with `ERROR: c_enum_tag`.
Unlike `struct_tag`/`union_tag`, resolving the tag through the adapter's cache is neither
possible (the cache holds only `struct`/`union` definitions, `cbmc_adapt`) nor necessary:
`migrate_type` collapses every `c_enum` to `signedbv[int_width]` regardless of the enum's
declared underlying width, so `fix_type` rewrites `c_enum_tag` to a bare `c_enum` and lets
migrate produce the identical int type. Contained to the CBMC-binary path (`fix_type` is never
reached by native frontends). Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across an
enum variable/comparison, enum arithmetic, explicitly-valued flag enums (`F_A | F_C`), and an
enum struct member (`cbmc_enum`), plus a negative case (`cbmc_enum_fail`: `BLUE == GREEN`
FAILED, confirming the value is really compared, not a vacuous pass). A C23 enum with a *fixed*
non-`int` underlying type would still collapse to `int` here — consistent with `migrate_type`'s
own `c_enum` handling, so not a new divergence — and is a migrate-level concern if it ever
matters.

### 4.4 Intrinsic & expression coverage (Phase 2) — 🔶 IN PROGRESS
`fix_expression` recognises a fixed set of expression ids that get their CBMC-raw operands
wrapped into the `"operands"` named-sub `exprt::operands()` expects; anything missing from
that set either passes through unwrapped (silent downstream breakage) or, if the id also
has no `migrate_expr` handler, aborts. Concrete gaps found and fixed by direct testing
against real CBMC binaries: `pointer_offset` was missing from the wrap-set despite
`migrate_expr` already supporting it — **this caused a segfault**, not a clean error, since
`migrate_expr`'s unary-operand access read past an empty operand list. `w_ok` and `rw_ok`
(CBMC's `r_or_w_ok_exprt` family alongside the pre-existing `r_ok`: `__CPROVER_w_ok` is the
writable-object-check counterpart, `__CPROVER_rw_ok` the combined read+write check — CBMC's
own typechecker builds all three from the same node type, distinguished only by id, per
`c_typecheck_expr.cpp`) had no support at all; both now get the same treatment as the
pre-existing `r_ok` stub (unconditionally `true` — a known-unsound placeholder,
`// FUTURE: call __ESBMC_r_ok / __ESBMC_w_ok / __ESBMC_rw_ok`; the `w_ok`-vs-CBMC-FAILED
case is a KNOWNBUG regression, `cbmc_w_ok_false`, mirroring the pre-existing `r_ok_false`
limitation). `same_object` was checked and needs no change — CBMC's typechecker desugars it
at parse time into `pointer_object(a) == pointer_object(b)`, so it never reaches the adapter
as a `same_object`/`same-object` node in the first place.

**Unary bit-builtins `popcount`/`bswap` — ✅ landed.** `__builtin_popcount` and
`__builtin_bswap32` lower to CBMC `popcount`/`bswap` ireps, both of which `migrate_expr`
already handles via `op0()` — but neither was in `fix_expression`'s operand-wrap set, so
CBMC's raw operands stayed in `get_sub()`, `op0()` read an empty operand list, and the
verdict was garbage/crash (the exact `isnan`/`pointer_offset` failure shape). Fixed by adding
`popcount`/`bswap` to the wrap-set. Verdict parity both directions, dual-solver
(`cbmc_popcount`/`_fail`, `cbmc_bswap`/`_fail`).

**Bit-count builtins `clz`/`ctz` — ✅ landed.** `__builtin_clz`/`__builtin_ctz` lower to CBMC
`count_leading_zeros`/`count_trailing_zeros` ireps, which `migrate_expr` has *no* handler for
at all (aborts with `migrate expr failed`) — and, unlike `popcount`/`bswap`, ESBMC has no
`clz`/`ctz` irep2 node either: the native frontend resolves `__builtin_clz` at *symex* time
(`run_builtin.cpp`) with a popcount-based bit-count formula, and does not model `__builtin_ctz`
at all. Rather than add a new irep2 node, `fix_expression` reproduces that same formula in terms
of ids `migrate_expr` already lowers — `clz(x) = width − popcount(x smeared down below its MSB)`
(mirroring `run_builtin.cpp` exactly) and `ctz(x) = popcount(~x & (x−1))` — so no new node is
needed and the CBMC path gains `ctz` coverage the native path still lacks. Scoped to the
`--binary` path, so it cannot perturb native handling (which never emits
`count_{leading,trailing}_zeros` as an expression). `clz(0)`/`ctz(0)` is UB; CBMC emits its own
`#bounds_check` zero-argument guard, matched independently. Verdict parity both directions,
dual-solver, across 32-/64-bit widths and a symbolic (no-`assume`) case
(`cbmc_clz`/`_fail`, `cbmc_ctz`/`_fail`).

**Rotate expressions `rol`/`ror` — ✅ landed.** `__builtin_rotateleft{8,16,32,64}` /
`__builtin_rotateright...` lower to CBMC `rol`/`ror` ireps (value, distance), which `migrate_expr`
has *no* handler for (aborts with `migrate expr failed`) — and, like `clz`/`ctz`, ESBMC has no
rotate irep2 node. `fix_expression` reproduces the rotate from ids `migrate_expr` already lowers
(`shl`, `lshr`, `bitor`, `bitand`, `-`): `rol(x, n) = (x << d) | (x >> (W − d))` and
`ror(x, n) = (x >> d) | (x << (W − d))`, where `d = n mod W`. CBMC takes the distance **mod the
width** (`rol(x, W) == x`, `rol(x, W + k) == rol(x, k)`); the width is always a power of two, so
`& (W − 1)` is the modulus. The complement `W − d` is likewise masked with `W − 1` so `d == 0`
produces a 0-bit shift rather than an (edge-case) full-width shift — `rol(x, 0)` then reduces to
`(x << 0) | (x >> 0) == x`. Scoped to the `--binary` path, so it never perturbs native handling
(which never emits `rol`/`ror`). Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across
`rol`/`ror` at 32- and 64-bit widths and the mod-width edge (`rol(x, 32) == x`,
`rol(x, 36) == rol(x, 4)`): `cbmc_rotate` (SUCCESSFUL) and `cbmc_rotate_fail` (a wrong expected
value → FAILED, confirming the rotation is really computed).

**Find-first-set builtin `find_first_set` — ✅ landed.** `__builtin_ffs`/`ffsl`/`ffsll`
lower to a CBMC `find_first_set` irep — the 1-based index of the least-significant set bit,
or 0 when the argument is zero — which `migrate_expr` has *no* handler for (aborts with
`migrate expr failed`), and, like `clz`/`ctz`, ESBMC has no `ffs` irep2 node and its native
path does not model `__builtin_ffs` at all. Rather than add a node, `fix_expression`
reproduces it from ids `migrate_expr` already lowers: `ffs(x) = (x == 0) ? 0 :
popcount(~x & (x − 1)) + 1`, where the `popcount(~x & (x − 1))` term is exactly the `ctz(x)`
formula reused from the `count_trailing_zeros` rewrite above. The `x == 0` guard is
load-bearing — `~0 & (0 − 1)` is all-ones, whose popcount is the type *width*, not 0 — so
without it `ffs(0)` would wrongly be `width + 1`. Scoped to the `--binary` path, so it cannot
perturb native handling (which never emits `find_first_set`). Verdict parity with CBMC,
dual-solver (Bitwuzla + Z3), across a 32-bit value, the zero-input guard, and a 64-bit
`ffsll` operand (`cbmc_ffs` SUCCESSFUL), plus an off-by-one negative that confirms the value
is really computed, not vacuously passed (`cbmc_ffs_fail`: `ffs(0x100) == 8` FAILED where the
true answer is 9).

**Bit-reversal expression `bitreverse` — ✅ landed.** `__builtin_bitreverse{8,16,32,64}` lower to a
CBMC `bitreverse` irep (reverse the bit order: bit `i` ↔ bit `W−1−i`), which `migrate_expr` has *no*
handler for (aborts with `migrate expr failed`) — and, like `clz`/`ctz`, ESBMC has no `bitreverse`
irep2 node. `fix_expression` reproduces it from ids `migrate_expr` already lowers (`bitand`, `shl`,
`lshr`, `bitor`) via the standard SWAR reversal — swap adjacent bits, then 2-bit groups, then 4-bit,
… doubling the group size each step: `acc = ((acc & mask_k) << k) | ((acc >> k) & mask_k)`, where
`mask_k` selects the low `k` bits of every `2k`-bit block (`0x5555…`, `0x3333…`, `0x0F0F…`, …). The
loop is width-generic (⌈log₂W⌉ steps for W = 8/16/32/64) and self-referential like the `clz` smear.
Scoped to the `--binary` path, so it never perturbs native handling (which never emits `bitreverse`).
Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_bitreverse` (32-bit alternating-bit
swap `0xAAAAAAAA → 0x55555555`, low-nibble-to-high `0x0F → 0xF0000000`, and a 64-bit MSB case) and
`cbmc_bitreverse_fail` (a wrong expected value → FAILED, confirming the reversal is really computed).

**`_Complex` type & expressions — ✅ landed.** A `_Complex double z = 3.0 + 4.0i` aborted
with `ERROR: complex` (`migrate expr failed`): CBMC emits a `complex` *type* (element type as
the sole positional sub) plus a family of complex expression ireps, none of which the adapter
normalised. ESBMC's own complex pipeline is complete — `complex_typet` is a
`struct_union_typet` with `(real, imag)` components, `migrate_type` maps it to
`complex_type2t` (read via `subtype()`), `constant_struct2t` explicitly admits complex-typed
aggregates, and the SMT layer encodes `complex_id` as a tuple sort — so the whole fix is
adapter-level rewrites into the exact shapes the native C frontend produces
(`clang_c_convert.cpp`, `clang_c_adjust_expr.cpp`):
- **Type** `complex` → move the positional element type into the `"subtype"` named-sub
  (`migrate_type` reads `to_complex_type(type).base_type()`, a direct `find("subtype")`) —
  the same normalisation `fix_type` already does for `pointer`/`array`. Needed in *both*
  `fix_type` (symbol-table types) and `fix_expression` (inline expression types), with the
  same type-vs-expression ambiguity as `"array"`: an expression always carries a `"type"`
  named-sub, a type never does.
- **Constructor** `complex(re, im)` → the native `"struct"` aggregate over the complex type.
- **Accessors** `complex_real`/`complex_imag` (`__real__`/`__imag__`) → `"member"` accesses
  on the `real`/`imag` components (the native `CK_FloatingComplexToReal`/`UO_Real` shape).
- **Casts to and from complex** (`typecast`) → real→complex becomes the `{value, 0}`
  aggregate (`CK_FloatingRealToComplex`), complex→complex a component-wise cast
  (`CK_FloatingComplexCast`), complex→real a `real`-member access discarding the
  imaginary part (C99 6.3.1.7, `CK_FloatingComplexToReal`); without these the cast
  reached the solver and died with "Typecast for unexpected type". Complex→`_Bool`
  cannot arise: goto-cc 6.8.0 itself crashes typechecking `if (z)`.
- **Arithmetic `+ - * /`** (complex-typed, either operand promotable from a scalar) →
  component-wise lowering copied from `adjust_expr_binary_arithmetic`, ieee ops on floatbv
  elements; previously a raw `add2t` over the tuple sort **segfaulted both solvers**.
  N-ary nodes (CBMC's simplifier can flatten `a+b+c`) are pre-folded to nested binaries.
- **Negation `unary-`** → component-wise negation. Notably `-z` **segfaults on ESBMC's
  native path** (the native frontend never lowers unary complex ops), so the CBMC path
  gains coverage native still lacks, as with `ctz`.
Deliberately not handled: GNU `~z` conjugation — CBMC 6.8.0 itself mis-models it (reports
FAILURE on a mathematically-true conjugation assert), so there is no parity target; it keeps
the pre-existing behaviour. **Deliberate divergence on `==` with ±0.0 components:** CBMC
6.8.0 compares complex equality **bitwise**, so `z == -z` with `z = 0.0` is FAILED there —
wrong per C99 6.5.9, which compares components as values (`+0.0 == -0.0` is true). ESBMC's
tuple equality yields the C-correct SUCCESSFUL on both solvers; matching CBMC would mean
manufacturing a known-wrong verdict, so this divergence is intentional (same policy as
`nanl`/`~z`, but in the other direction — here ESBMC is the correct one). Verdict parity
with CBMC, dual-solver (Bitwuzla + Z3), across
construction, `__real__`/`__imag__`, all four binary ops (incl. an exact-dyadic division
`(5+5i)/(3-i) == 1+2i`), a three-term sum, scalar promotion (`a * 2.0`), complex `==` on
exact values, negation, a double→float complex cast, a complex→double cast, `_Complex
float` arithmetic, and GCC's integer `_Complex int` (non-ieee component ops)
(`cbmc_complex` SUCCESSFUL), plus a wrong-imaginary-part negative
(`cbmc_complex_fail`: `__imag__ ((1+2i)*(3-1i)) == 4` ⇒ FAILED, confirming the arithmetic is
really computed).

**Overflow predicates `overflow-<op>` — ✅ landed.** `__builtin_add_overflow_p`/
`__builtin_sub_overflow_p`/`__builtin_mul_overflow_p` lower to CBMC's bool-typed `overflow-+`/
`overflow--`/`overflow-*` predicate ireps (distinct from `overflow_result-<op>`, which returns
the value+flag pair and was already handled). `migrate_expr` fully supports the whole
`overflow-<op>` family (`convert_operand_pair` → `overflow2tc`), but none were in
`fix_expression`'s operand-wrap set, so their operands stayed in `get_sub()`, `convert_operand_pair`
read an empty operand list, and the verdict **segfaulted** (the exact `isnan`/`popcount` failure
shape). Fixed by adding the family to the wrap-set: `+`/`-`/`*` are exercised by the builtins,
and `/`/`mod`/`shl`/`unary-` share the identical single-mechanism wrap requirement (added for
completeness). Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across genuine
add/sub/mul overflow at `INT_MAX`/`INT_MIN` and a no-overflow negative (`cbmc_overflow_p`), plus
a false-overflow claim (`cbmc_overflow_p_fail`: `2 + 3` reported as overflowing ⇒ FAILED).

**Float inequality `ieee_float_notequal` — ✅ landed.** CBMC represents a float `!=`
as an `ieee_float_notequal` irep (IEEE-754 semantics: `NaN != NaN` is true), the exact
counterpart of the already-handled `ieee_float_equal`. But only `ieee_float_equal` had an
adapter rewrite (`→ "="`); `ieee_float_notequal` had **no** `migrate_expr` handler, so any
CBMC binary containing a float `!=` **aborted** with `migrate expr failed` — including every
libm model that guards on `x != x` (e.g. `exp`'s `isnan`/`isfinite` inline checks, which is
how it first surfaced). Fixed in `fix_expression` by rewriting `ieee_float_notequal` to
ESBMC's native `notequal`, whose floatbv SMT encoding already implements IEEE semantics
(verified: `float n=0.0f/0.0f; assert(n != n);` verifies SUCCESSFUL natively) — so the
rewrite is faithful, not just crash-avoiding. Mirrors the `ieee_float_equal → "="` line
exactly; `notequal` is already in the operand-wrap set. Verdict parity tested both directions
(`cbmc_float_ne` SUCCESSFUL / `cbmc_float_ne_fail` FAILED) plus a NaN case that pins the IEEE
semantics rather than mere crash-avoidance (`cbmc_float_ne_nan`: `n != n` on `n = 0.0f/0.0f`
verifies SUCCESSFUL — a bitwise-equality `notequal` would report FAILED here), dual-solver
(Bitwuzla + Z3).

**Quantifier predicates `forall`/`exists` — ✅ landed.** `__CPROVER_forall`/`__CPROVER_exists`
lower to CBMC `forall`/`exists` ireps, which `migrate_expr` already handles via `op0()`/`op1()`
(bound symbol, predicate) — but neither was in the operand-wrap set, so `op0()` read an empty
operand list and **segfaulted** (the exact `isnan`/`popcount` failure shape). Three coupled
fixes were needed for verdict parity, not just crash-avoidance:
- **Wrap `forall`/`exists`** so their operands reach `migrate_expr`.
- **Unwrap the bound-variable `tuple`.** CBMC binds the quantifier variable(s) inside a `tuple`
  node in the first operand; ESBMC's `forall2t`/`exists2t` (and `smt_solver.cpp`) expect
  `side_1` to be the bound *symbol* itself, so `migrate` aborted with `ERROR: tuple`. The
  adapter unwraps a single-symbol tuple to the bare symbol; a multi-binder tuple is left
  untouched (ESBMC binds exactly one symbol) so it aborts cleanly rather than silently dropping
  binders.
- **Wrap `=>` implication.** Quantifier guards use `guard ==> body`; `migrate_expr` lowers `=>`
  to `implies2t` via a wrapped operand pair, but `=>` was missing from the wrap-set, so a
  guarded `forall` segfaulted after the first two fixes. (Valid in any boolean context, not just
  quantifiers.)
- **`goto_check` skips quantifier bodies.** A universally/existentially bound variable ranges
  over its whole type; its body is a pure predicate, not executed code, so `goto_check`'s bounds/
  overflow/div-by-zero instrumentation over the bound variable is meaningless — `a[i]` inside
  `forall i . (0<=i<n) ==> a[i]==0` is **not** a real out-of-bounds access. Previously
  `check_rec` descended into the body with an empty guard and emitted a spurious bounds check
  (false **FAILED** where CBMC says SUCCESSFUL — a soundness divergence, worse than a crash).
  A new `forall_id`/`exists_id` case returns without recursing, matching CBMC (which emits no
  such checks inside a quantifier) and letting the SMT array theory model the body. This also
  fixes the identical pre-existing gap on ESBMC's own native `__ESBMC_forall` (a bare
  `forall(i, a[i]==0)` spuriously bounds-failed before this change); the existing native
  quantifier suites, which dodge it via a `(guard)?body:1` ternary, are unaffected.
Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across a holding `forall`
(`cbmc_forall` SUCCESSFUL), a violated `forall` (`cbmc_forall_fail` FAILED — confirms the body
is really evaluated, not vacuously skipped), and an `exists` witness (`cbmc_exists` SUCCESSFUL).

**`__CPROVER_assume`/`assert` — confirmed not applicable (2026-08-30).** The note guarded this
on "only relevant if they surface as expressions rather than instruction-level ASSUME/ASSERT";
they do not. `--goto-functions-only` on a binary using both shows them as bare `ASSUME x > 0 &&
x < 10` / `ASSERT y > 0` instructions, and the statement census over 38 binaries finds no
`code/assume` or `code/assert` at all. Semantics agree too: an assumption constraining a later
assertion (`cbmc_assume_assert`), an assertion the assumption does not license
(`..._fail`), and contradictory assumptions making an `assert(0)` vacuously pass on both
engines (`cbmc_assume_contradiction`). Remaining in this list:
`byte_update`, big-endian byte ops (`byte_extract_big_endian`,
`byte_update_little_endian`/`_big_endian` are absent from the wrap-set and have `migrate_expr`
support, but goto-cc/goto-instrument never persist them into a `.goto` — they are introduced by
CBMC's own symex flattening, so a Kani-derived binary is needed to reproduce and test). **That audit is done (2026-08-30, PR #7423).** Method: instrument `fix_expression` to print
every irep id and every `statement` id it sees, run it over 38 goto-binaries spanning plain C,
aggregates, bitfields, unions, enums, floats, quantifiers, and every contract shape, and count
ids by how many *distinct* binaries they appear in — that separates the vocabulary from
program identifiers, which a single-run id list does not.

The statement vocabulary is complete and small:

| container | statements seen |
|---|---|
| `code` | `return`, `function_call`, `assign`, `skip`, `decl`, `dead`, `label`, `ifthenelse`, `expression`, `block`, `free` |
| `side_effect` | `function_call`, `assign`, `nondet` |

All are handled. The two that looked most dangerous — `side_effect/function_call` and
`side_effect/assign`, i.e. a call or an assignment in *expression* position, the shape that
made `object_size` crash — turn out to be lowered by `goto-cc` before it persists them:
`int x = (y = 3) + 1;` and `int x = bump() + bump();` both agree with CBMC
(`cbmc_side_effect_{assign,call}`).

Of the expression ids in wide use, exactly one is matched by neither the adapter's wrap-set nor
`migrate`: **`integer`**, CBMC's unbounded mathematical integer. It is benign in practice —
nothing throws on it, since it survives only as the type of nodes that are rewritten before
migration — and an experimental mapping to a pointer-width `signedbv` changed no verdict.
`infinity` is handled by `migrate`.

**The audit's ceiling, stated so it is not mistaken for completeness:** this enumerates what
`goto-cc` and `goto-instrument` *persist*. CBMC's symex-internal vocabulary — `byte_update`,
`byte_extract_big_endian` — never reaches a `.goto` from those tools and still needs a
Kani-derived binary to exercise.

Confirmed **not** a gap: the `printf` family. CBMC inlines its own
`<builtin-library-printf>` model (a bodied function returning `__VERIFIER_nondet_int`), so
`printf` reaches the adapter as a *bodied* function, not a bodyless external — ESBMC loads
it and matches CBMC's verdict with no rewrite. §4.8's speculation that it shares the
bodyless-external shape does not hold for CBMC 6.8.0.

**Float-classification predicates, investigated by direct testing against real CBMC
binaries.** `math.h`'s `isnan`/`isinf`/`isnormal` lower (via `__builtin_isnan` etc.) to
CBMC ireps of the same name, which `migrate_expr` already fully supports (unary,
`op0()`) — but none were in the adapter's operand-wrap set, so all three **segfaulted**
(`op0()` on an empty operand list). Fixed by adding `isnan`/`isinf`/`isnormal` (plus
`isfinite`/`nearbyint`/`signbit`, defensive — `migrate_expr` supports all three, but this
corpus never exercises them: `isfinite`/`nearbyint` fall back to an unimplemented-function
nondet return in both CBMC's own model and ESBMC's libm operational model, sidestepping
the exprt path entirely on both sides; `signbit` is ESBMC's own id for the
sign-extraction predicate — real CBMC binaries emit `"sign"`, which the adapter now
renames to `"signbit"` for exactly the `isinf` path documented below).
Segfault→crash-free confirmed for `isnan`/`isinf`/`isnormal` via real CBMC binaries.

**Float-arithmetic type promotion — ✅ landed.** `isnan` didn't reach CBMC's verdict
because of an *unrelated* Phase 2 gap: CBMC emits float division as a plain `"/"` node,
and `migrate_expr`'s `"/"` handler (`exprt::div` → `div2tc`) is type-blind, always
building the generic (non-IEEE) division regardless of operand type. ESBMC's own C
frontend avoids this by promoting `"/"`/`"+"`/`"-"`/`"*"` to
`"ieee_div"`/`"ieee_add"`/`"ieee_sub"`/`"ieee_mul"` whenever the type is `floatbv`
(`clang_c_adjust_expr.cpp::adjust_float_arith`); the CBMC adapter had no equivalent
promotion, so `goto_check.cpp`'s division-by-zero property (which explicitly skips
`ieee_div`, "as it's defined behavior") wrongly fired on CBMC-sourced float division.
Fixed by porting the same type-driven promotion into `fix_expression`: `isnan` now
matches CBMC's verdict exactly (reclassified `cbmc_isnan` KNOWNBUG→CORE), and general
float arithmetic from CBMC binaries is verdict-tested directly (`cbmc_float_arith`,
`cbmc_float_arith_fail`). Contained to the CBMC-binary path only — `fix_expression` is
never reached by ESBMC's native frontends, so this cannot regress native C/C++/Python.
Incidentally, promoting `+`/`-`/`*` (not just `/`) also gives CBMC-sourced float
arithmetic the overflow/NaN instrumentation `goto_check.cpp` applies to `ieee_*` nodes,
which the untyped generic path silently skipped entirely (not wrongly instrumented —
just uninstrumented). Two scope cuts, both intentional and low-risk, left for follow-up:
- **SIMD/vector floats.** `adjust_float_arith`'s `is_vector() && subtype().is_floatbv()`
  fallback isn't replicated — a CBMC float-vector `"+"` node has `type: vector`, not
  `floatbv`, so the promotion simply doesn't fire (identical to pre-fix behaviour, no
  regression, just unaddressed). No CBMC-vector-binary test corpus exists yet to verify
  against.
- **Rounding-mode symbol dependency.** The promoted `ieee_*` nodes rely on
  `migrate_expr` defaulting to `c:@__ESBMC_rounding_mode` when no explicit
  `rounding_mode` operand is present — that symbol isn't defined by the CBMC
  reader/adapter itself, only by `parseoptions/goto_program.cpp`'s `synthesize_cprover_additions`
  step, which every normal `--binary` invocation runs. `--no-cprover-additions` skips it,
  but currently fails earlier for an unrelated reason (`main symbol not found`) before
  this would matter — so no live bug today, but a latent gap if that unrelated failure is
  ever fixed independently. `src/ld-frontend/ir_gen/ld_converter.cpp` already solves the
  identical problem for a different frontend by defining the symbol itself, guarded by
  `find_symbol`, if absent — the CBMC adapter should do the same rather than depend on an
  unrelated driver step always running first.

**`isinf` sign-bit predicate — ✅ landed.** glibc's `isinf` (via `__builtin_isinf_sign`)
additionally uses CBMC's `"sign"` predicate — a sign-bit extraction typed `bool`, used
directly as the condition of the classifier's `x ? -1 : 1` ternary. It has no
`migrate_expr` counterpart under that name; ESBMC's own equivalent is `"signbit"`, but
that irep is structurally fixed to `int32` (`ESBMC_DEFINE_OVERFLOW_INT32_1OP`), returning
1 iff the sign bit is set. The root cause was purely this `bool`-vs-`int32` type mismatch:
feeding an `int32` where the ternary condition demands a `bool` (rename-only reproduces it
as `goto_check.cpp`'s `is_bool_type(i.cond)` assertion — the int32 signbit sitting in the
ternary's condition slot). Fixed entirely in the adapter's `fix_expression`: CBMC's
bool-typed `sign(x)` is rewritten to `notequal(signbit(x), 0)` — exactly the form ESBMC's
own C frontend emits for a sign-bit test in boolean context
(`clang_c_adjust_expr.cpp::__builtin_isinf_sign` wraps `signbit` in `typecast(_, bool)`,
which is the same predicate). `signbit2t`'s well-exercised `int32` SMT encoding
(`convert_signbit`) is left untouched, so the earlier `retype`-based attempt's downstream
Bitwuzla error ("expected Boolean term") never arises.

The fix **must** be CBMC-scoped, not in the shared `migrate_expr`: a `migrate`-level "if
the signbit exprt is `bool`-typed, wrap in `!= 0`" gate looks equivalent but *regresses
native float tests* (`Float_lib1`, `Float-no-simp9` crash in Bitwuzla `mk_eq` on a
width mismatch). ESBMC's own libm models routinely produce bool-typed `signbit` ireps too
(the `typecast(signbit, bool)` above, folded), and baseline relies on `migrate` collapsing
them to the bare `int32` node — native parents accept the `int32`, only CBMC's strict
ternary condition does not. Since the two are structurally identical (bool-typed `signbit`,
float operand), `migrate` cannot tell them apart; `fix_expression` runs only on the CBMC
`--binary` path, so doing the rewrite there is the only way to fix `isinf` without
perturbing native handling. `isinf` now matches CBMC's verdict exactly (reclassified
`cbmc_isinf` KNOWNBUG→CORE; negative direction covered by `cbmc_isinf_fail`).

**Variadic functions (`va_start`) — decline cleanly instead of `abort()` (✅ landed).**
CBMC lowers `va_start(ap, last)` to a `side_effect` that points the `va_list` at the last
named parameter and then walks the stack for each `va_arg` (which it lowers to a raw
`*(T *)ap` dereference). ESBMC models variadic arguments as **discrete per-call symbols**
(`<fn>::va_argN`, `symex_function.cpp`), not a contiguous stack, so CBMC's pointer walk cannot
recover them — and `migrate_expr` `abort()`ed (SIGABRT/rc=134) on the unrecognised `va_start`
statement. `fix_expression` now `throw`s a clean error the `create_goto_program` handler turns
into a graceful exit (matching §4.7). Correct `<stdarg.h>` support on the `--binary` path needs
a contiguous vararg layout and is future work. Pinned by `cbmc_va_start`. **Other deep,
still-unsupported constructs found by the same construct sweep** (each declines/diverges, none
a quick adapter rewrite): `setjmp`/`longjmp` (non-local control flow; ESBMC returns a spurious
FAILED where CBMC proves SUCCESSFUL), and SIMD vector types (`__attribute__((vector_size))` —
CBMC lowers element-wise but ESBMC's vector SMT encoding hangs in the solver).
**CPROVER pointer/introspection intrinsics — swept 2026-07-18.** `__CPROVER_POINTER_OBJECT`,
`__CPROVER_POINTER_OFFSET`, `__CPROVER_same_object`, `__CPROVER_r_ok`, and `__CPROVER_assume`
already verify to CBMC parity. The gaps found then:
- **`__CPROVER_DYNAMIC_OBJECT` (`is_dynamic_object`) — ✅ landed.** `fix_expression` rewrites
  it to `p != NULL && __ESBMC_is_dynamic[pointer_object(p)]`, the body of the C library's
  `__CPROVER_DYNAMIC_OBJECT`. The additions always link the array, zero-initialised, so a binary
  that never calls `malloc` reads false. Pinned by the `cbmc_dynamic_object*` tests. Still open:
  CBMC's default `--pointer-primitive-check`, which fails the primitive on a freed or invalid
  pointer, has no `--binary` counterpart, so ESBMC reports SUCCESSFUL there.
- **`__CPROVER_OBJECT_SIZE` (`object_size`)** — migrates (`→ c:@F@__ESBMC_get_object_size`,
  already in the wrap-set) but the SMT **encoding hangs in the solver** (same class as the SIMD
  vector hang, §4.4) — a solver-performance item, not an adapter gap.
**`__CPROVER_array_set` — ✅ landed (whole-object arrays).** `ARRAY_SET` carries no length: the
extent is the pointee array's own, which is exactly what an `array_of` over that array's type
expresses, so the recovered target supplies what the operand does not. `rewrite_array_set_fill`
rewrites the instruction into `ASSIGN arr := array_of((elem)v)`. Two constraints, both found by
probing CBMC rather than assumed:
- **The target must be an array-typed *symbol*.** CBMC (6.11, measured) fills from the pointer
  to the end of the object it lands in, by that object's element type, so an `array_of` over the
  array matches only when the array *is* the entire object. A non-zero subscript and a 2-D array
  are left to the pointer rewrite below or declined.

**Through a pointer (PR #11450, #11424).** `rewrite_array_set_call` turns any other
`ARRAY_SET p v` into `__cbmc_array_set_impl(p, (unsigned char)v)`, a `memset` from `p` to the
end of its object. That matches CBMC when the fill is zero or the object holds bytes, which is
taken from `p` pointing to bytes (Kani's buffers, verify-rust-std #804). A nonzero fill through
a `char *` into an object CBMC types with wider elements (`(char *)int_array`, or
`malloc(k * sizeof(int))`) differs, so the adapter warns; `cbmc_array_set_byte_pointer_typed` is
the KNOWNBUG. Other pointers with a nonzero fill, such as the `int` member in
`cbmc_array_set_member` (CBMC leaves `a[1] == 0x04040404`), are still declined. An invalid
pointer raises ESBMC's own dereference properties, which CBMC does not report.
- **The fill is *converted* to the element type, not reinterpreted** — `__CPROVER_array_set(d, 5)`
  on a `double[]` leaves `5.0`, and a `char[]` takes `(char)300` — so the value is wrapped in a
  typecast. Without it a differently-kinded fill reaches the solver as an `array_of` whose
  operand sort disagrees with the array's, which Bitwuzla rejects outright (`terms with
  mismatching sort`).
Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_array_set_fill` (int, `double`
taking an int fill, and a symbolic fill whose elements must agree) SUCCESSFUL,
`cbmc_array_set_fill_fail` (wrong expected element) FAILED. The pre-existing `cbmc_array_set`,
which pinned the decline, now expects SUCCESSFUL. The JBMC zero-fill shape keeps its earlier
`__ESBMC_memset` rewrite (it fills a heap payload, which has no array symbol to name).

**`__CPROVER_array_copy` / `__CPROVER_array_replace` — ✅ landed (same extent).** Both previously
reached migrate as unhandled `code` statements (`ERROR: code`, an abort rather than a decline).
They coincide exactly when the two arrays have the same type — a whole-array `ASSIGN dst := src`
— and part company only on mismatched extents, where neither remainder is a whole-array
assignment: a longer `array_copy` destination is left **unconstrained** past the source extent
(probed against CBMC: `d2[3] == 8` FAILS after copying a 2-element source into a 4-element
destination), while `array_replace` overwrites only the prefix and **preserves** the tail
(`r[3] == 0` holds). Mismatched extents are therefore declined rather than approximated in
either direction. The `whole_array_target` helper is shared with `array_set`, so the same
whole-object constraint applies to both operands. Verdict parity with CBMC, dual-solver:
`cbmc_array_copy` (equal-extent copy, equal-extent replace, a value-not-alias check that
mutating the source afterwards leaves the destination alone, and a symbolic `char` copy)
SUCCESSFUL, `cbmc_array_copy_fail` (destination asserted to keep its pre-copy value) FAILED,
and `cbmc_array_copy_extent` pinning the declined mismatched-extent case.

**`__CPROVER_array_equal` — ✅ landed (same extent), and it exposed an ESBMC array-equality
gap.** The codet is the odd one of the family: it carries its own destination — the `bool`
temporary CBMC declares for the call's value — as a *third* operand, so the result lands there
rather than on either array. The obvious lowering, a whole-array `ASSIGN result := (lhs ==
rhs)`, is **wrong on ESBMC**: two arrays whose every in-bounds element is equal still compare
**may-differ** (`cbmc_array_equal`'s symbolic case reported FAILED on both Bitwuzla and Z3,
with and without initialisers, where CBMC — which flattens arrays to fixed-size tuples —
answers equal). `rewrite_array_equal` therefore spells the comparison out per element,
`result := lhs[0] == rhs[0] && … && lhs[n-1] == rhs[n-1]`, taking `n` from the array type's own
size constant and declining past a 4096-element guard. That sidesteps the encoding question
entirely; **ESBMC's whole-array `==` remains a separate open item** worth its own issue, since
nothing in the native C path can reach it (C has no array `==`). Differing types are declined:
CBMC answers `false` for them, but two spellings of one type would compare unequal as ireps
while CBMC calls them equal, so synthesising that `false` risks a wrong verdict where a decline
only costs a case. Verdict parity, dual-solver: `cbmc_array_equal` (equal, differing-in-one-
element, symbolic-equal, symbolic-differ, and `char`) SUCCESSFUL, `cbmc_array_equal_fail`
FAILED, `cbmc_array_equal_extent` pinning the decline.

**`__CPROVER_havoc_object` — ✅ landed.** `HAVOC_OBJECT p` is size-implicit like `array_set`,
and was declined with it — but a *whole-symbol* assignment needs no extent, so the shapes whose
object is statically recoverable now translate. `rewrite_havoc_object` rewrites the instruction
into the `ASSIGN <object> := side_effect("nondet")` the native pipeline would produce (migrate
maps that to `sideeffect2t::allockind::nondet`, no new node). The operand is a `void *`, so
`havoc_target` peels the typecasts, **requires an `address_of`**, then walks `index`/`member`
down to the base symbol: CBMC havocs the *entire object containing the target*, so `&a[0]` from
an array decay and `&s.x` must reach `a` and `s`, not one element or one field. The `address_of`
requirement is load-bearing — without it `havoc_object(p)` on a `malloc` result reaches the walk
as the symbol `p` and havocs the **pointer** rather than the heap object it designates, a
different program rather than a weaker one; that case keeps the clean decline. Verdict parity
with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_havoc_object` (array, struct-member address and
scalar, each re-initialised after the havoc) SUCCESSFUL, `cbmc_havoc_object_fail`
(`havoc_object(a)` then `a[2] == 3`, the whole-object semantics the operand's `&a[0]` shape
hides) FAILED — confirming the value is really dropped, not vacuously passed — and
`cbmc_havoc_object_heap` pinning the declined pointer-value case. This also unblocks part of
§4.6: contract `assigns`-clause instrumentation is what emits `havoc_object` in practice.

**Computed `goto` (GNU labels-as-values) — ✅ landed.** A `goto *p` over
`void *t[] = {&&a, &&b}` reached the adapter as `address_of(label{identifier})` expressions
(the label operand is typed `empty`), which `migrate_type` has no case for — it `abort()`ed
with `ERROR: label`. ESBMC's own C frontend rejects indirect gotos outright
(`ESBMC currently does not support indirect gotos`), so there is no native representation to
mirror. But **CBMC has already lowered the indirect jump** at `goto-cc` time into a concrete
conditional chain — `IF t[k] == address_of(label "a") THEN GOTO …; IF … "b" …` — so no
indirect-goto symex is needed: the label addresses are only ever *compared for equality*,
never dereferenced. `fix_expression` therefore rewrites each `address_of(label X)` into a
unique non-null `(void *)K` constant (a `typecast` of a per-label counter to the pointer
type), so those equality comparisons resolve to CBMC's control flow. Same-named labels in
different functions would share a `K`, but comparing label addresses across functions is
undefined and cannot occur in a valid program. Scoped to the `--binary` path, so it never
perturbs native handling. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across a
3-way dispatch table (concrete selectors 0/1/2 and a symbolic in-range selector) —
`cbmc_computed_goto` SUCCESSFUL — and a wrong-branch negative (`cbmc_computed_goto_fail`:
`goto *t[1]` asserted to land on label `a` ⇒ FAILED), confirming the jump really targets the
selected label rather than a nondet branch.

#### `__CPROVER_OBJECT_SIZE` on the `--binary` path — ✅ FIXED (PR #7410)

An eight-line harness — `char *p = malloc(16);`
`__CPROVER_assert(__CPROVER_OBJECT_SIZE(p) == 16, ...)` — verified SUCCESSFUL under CBMC and
**SIGSEGV**'d ESBMC during SMT encoding (`smt_solver.cpp::convert_assign` ->
`hash_value(expr2tc)` on a null container). Two defects sat behind it.

1. **A code node in an expression position.** `migrate.cpp` maps CBMC's `object_size` irep
   through `invoke_intrinsic`, which returns a `code_function_callt` — a *statement*. CBMC
   serialises `object_size` inside an assignment's RHS, and nothing on the `--binary` path
   lifted it: `remove_sideeffects` is a `goto_convertt` member and goto_convert never runs on a
   loaded binary, so the code node reached the solver as a value.
2. **Bytes versus elements.** `__CPROVER_OBJECT_SIZE` is a **byte** count;
   `__ESBMC_get_object_size` returns the addressed array's **element count**. Measured, the two
   coincide on *every heap* object — `malloc` yields a byte-array object, so element count is
   already byte count, for `int *p = malloc(16)` as much as for `char *` — and diverge on a
   **typed** array: `int garr[4]` is 16 bytes and 4 elements. A heap-only harness therefore
   cannot tell the mappings apart; `cbmc_object_size_static` is the test that can.

**Fix.** `object_size` now migrates to `__ESBMC_builtin_object_size(p, 0)` — byte-valued,
GCC type-0 semantics, and it resolves heap, stack and static objects alike
(`object_size.cpp:12`) — and a new `lift_call_expressions` pass
(`src/goto-programs/lift_call_expressions.{h,cpp}`, run beside `link_cbmc_libc_bodies`) hoists
any call nested inside an expression into `tmp = call(...)` before its instruction. The pass
also registers the callee in `function_map` when absent: symex answers an intrinsic by name and
needs no body, but `goto_inline` resolves every call through `function_map` first, and a
*native* goto-binary (goto-transcoder's Rust output) compiles no C, so nothing else declares
it. `__ESBMC_builtin_object_size` also gains the declaration it never had beside
`__ESBMC_get_object_size`; the `__builtin_object_size` macro was already expanding to it.

**Ruled out — do not retry.** Mapping `object_size` to `dynamic_size2tc` is very tempting: a
plain expression (no lifting, no crash) lowering to `__ESBMC_alloc_size[POINTER_OBJECT(p)]`, a
byte count, and both heap harnesses pass with it. But `__ESBMC_alloc_size` is populated for
*dynamic* objects only, so `int garr[4]; int sarr[4];` — which CBMC proves — comes back FAILED.
No expression-level encoding can work: a stack or global object's byte size is not recoverable
from the pointer's *type* (`int *` into `int[4]` gives 4, not 16), so the object has to be
resolved by `dereference`, which is symex machinery.

Pinned by `regression/goto-transcoder/cbmc_object_size{,_bytes,_static}` and the
`{,_static}_fail` counterparts.

#### Expression-id sweep — 2026-08-30 (§4.4)

The adapter's allow-list is the productive vein: two sittings over it produced a crash
(`object_size`, PR #7410) and an unsound miss (`r_ok`, PR #7411). A third pass probed eight
more ids with a small C harness each, `goto-cc`'d, run under `cbmc` against `esbmc --binary` in
both polarities. **All eight agree**, and all sixteen harnesses are now pinned as
`regression/goto-transcoder/cbmc_expr_*`: `overflow-shl`, `overflow-unary-`, `signbit`,
`isfinite`, `pointer_object`, `ieee_sqrt`, `struct`/`array_of` aggregate literals, and
`byte_extract_little_endian` (reached by union punning).

A fourth pass closed the list: `lshr`/`ashr`, `address_of` + `index` + `dereference`,
`nearbyint`/`ieee_fma`/`abs`, `isnormal`, and `array_of` on a **nondet** extent (a VLA). All
five agree in both polarities, pinned as `cbmc_expr_{shifts,pointer_index,libm_ops,isnormal,
vla_extent}{,_fail}` — that pass was measured against a clean `master` build rather than the
branch stack, so the agreement is not an artefact of the fixes above. **The allow-list now has
per-id coverage end to end**; what it produced along the way was one crash (§`object_size`) and
one unsound miss (`r_ok`), both fixed.

**Two harness traps worth repeating.** A verdict that *agrees* can still be vacuous: CBMC
reports `no body for callee` and fails the assertion for that reason, which looks like
agreement when ESBMC fails for its own. Check the failing claim, and grep the CBMC run for
`no body`. In particular `__CPROVER_signbit` and `__CPROVER_isfinite` do not exist —
`signbit()` from `<math.h>` works, but `isfinite()` lowers to `__builtin_isfinite`, which
cbmc 6.5.0 does not model, so the only usable spelling is `__CPROVER_isfinited`. The same
applies to `isnormal` (`__CPROVER_isnormald`). Second trap: pass `--unwind` to **both** engines
— the VLA harness returned no CBMC verdict at all until CBMC got one too, which reads as a
divergence when it is a missing flag.

#### Contract write-set clauses need both CPROVER work-streams — ✅ (PR #7415)

`__CPROVER_assigns(__CPROVER_object_whole(p))`, with or without `__CPROVER_frees(p)`, verifies
SUCCESSFUL under CBMC and under ESBMC — **but only with the `is_fresh` bridge and the
`object_size` lifting pass applied together**. Measured on each alone it looks like a defect,
and it is not:

| build | verdict | why |
|---|---|---|
| `master` | SIGSEGV | `object_size` reaches the solver as a code node |
| `is_fresh` bridge only | SIGSEGV | same — that stream does not touch `object_size` |
| `object_size` stream only | FAILED | `__CPROVER_is_fresh` in the `requires` is still bodyless, so the pointer is unconstrained and every dereference check fails |
| **both** | **SUCCESSFUL** | matches CBMC |

`regression/goto-transcoder/cbmc_contract_frees` was pinned KNOWNBUG on the strength of the
third row. It is a CORE test here. The lesson is narrower than "measure before believing":
when two independent fixes are in flight, a harness that touches both has **no meaningful
verdict on either branch alone**, and reporting one is worse than reporting nothing.

#### Object size is a property of the object, not the pointer (§4.4) — ✅ (PR #7417)

`intrinsic_builtin_object_size` derived the extent from the **pointer's subtype** whenever the
resolved object was not an array. Type-0 `__builtin_object_size` and `__CPROVER_OBJECT_SIZE`
both mean "how big is the thing this addresses", so the object has to win. Taking the subtype
reported `sizeof(*p)` instead:

- `0` through a `void *` — `__CPROVER_OBJECT_SIZE(&scalar_static)` FAILED where CBMC proves it;
- `1` through the `signed char *` CPROVER's write-set checks cast to — so a stack `int` came
  back as one byte and `Check that i is valid` FAILED on every
  `goto-instrument --apply-loop-contracts` binary, again where CBMC proves it;
- `sizeof(struct S)` through a `struct S *` walking a `struct S[4]`, where the subtype resolved
  through the symbol table rather than the object — 8 against GCC's 32.

All three are fixed by preferring the dereferenced object's type. **The array-only tests hid
it**: `cbmc_object_size{,_bytes,_static}` all address arrays, where the old code already
preferred the object. `cbmc_object_size_scalar`, `cbmc_loop_invariant` and
`builtin_object_size17{,_fail}` cover the three shapes it missed; restoring the pre-fix helper
fails `builtin_object_size17{,_fail}`, `cbmc_loop_invariant` and `cbmc_contract_global_assigns`
across `regression/{esbmc,extensions,goto-transcoder}`.

Also measured while probing contracts, and *not* defects:

- `__CPROVER_old` in an `ensures` agrees in both directions once the arithmetic is bounded.
- **CBMC checks signed overflow by default and ESBMC does not.** An unbounded `*p + 1` makes
  CBMC report FAILED and ESBMC SUCCESSFUL on the *same* contract — a defaults difference, not a
  contracts gap. Bound the arithmetic, or pass `--overflow-check`, before reading anything into
  such a divergence.

#### IEEE-754 rounding mode — ✅ FIXED (PR #7428)

Listed as open in §4.4; it was two distinct gaps, both now closed.

1. **The symbol never connected.** A CBMC program sets `__CPROVER_rounding_mode`, but every
   float operation `migrate` builds reads ESBMC's own `c:@__ESBMC_rounding_mode`
   (`irep2_expr.h`). Two different symbols, so the write was inert: CBMC proves `1.0/3.0`
   differs between `FE_DOWNWARD` and `FE_UPWARD`, ESBMC reported FAILED. `fix_expression` now
   points the writes at the symbol the reads use.
2. **`fesetround` had no body.** It arrives as a bodyless `FUNCTION_CALL`, so even with the
   symbol connected the mode never changed. ESBMC has the operational model already
   (`c2goto/library/fenv.c`); `fesetround`/`fegetround` join the libc body bridge, exactly as
   `ceil`/`strlen` did.

Both paths now agree with CBMC in both polarities — `cbmc_rounding_mode{,_fail}` (direct
`__CPROVER_rounding_mode` writes) and `cbmc_fesetround{,_fail}` (the `<fenv.h>` route).

**Also audited while here — `ceilf`/`floorf`/`truncf`/`roundf` "out of shape" is accurate but
not a gap.** They do route through the libm operational model rather than an expression form,
and they work: all of `ceil`/`floor`/`trunc`/`round` agree with CBMC across `f`, plain and `l`
variants (`cbmc_libm_rounding{,_fail,_long}`).

### 4.5 Symbol metadata (Phase 2) — 🔶 thread_local translated, remaining flags audited
The adapter maps a subset of symbol flags (`is_type`, `is_macro`, `is_parameter`, `lvalue`,
`static_lifetime`, `file_local`, `is_extern`).

**`is_thread_local` — ✅ translated.** `symbolt::is_thread_local` exists in ESBMC and is
honoured by symex (per-thread L1 renaming, `renaming.cpp`) and the race analysis
(`rw_set.cpp`), so the flag now round-trips via the same irept attribute the native
`to_irep`/`from_irep` pair uses — but **only for static-lifetime symbols**, where it means
genuine TLS (`_Thread_local` globals, CBMC's `__CPROVER_rounding_mode`). CBMC sets the bit
on *every* stack-allocated symbol (locals, parameters, return slots), which are per-frame in
ESBMC by construction; those are dropped silently instead of warned about — previously every
`--binary` load emitted five-plus `dropping 'thread_local'` warnings on a hello-world.
Today the flag is observably inert on this path (CBMC `START_THREAD`/`END_THREAD`
instructions are rejected at load, §4.1, so only single-threaded binaries get this far, and
single-threaded TLS is semantically a plain static) — translating it is forward-correctness
for when thread instructions land. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3):
`cbmc_thread_local` (TLS counter increment + a volatile global read) SUCCESSFUL /
`cbmc_thread_local_fail` (wrong expected counter) FAILED.

**Audited, still dropped — re-measured 2026-08-30 rather than left as an assertion:**

- **`is_volatile` never fires.** CBMC keeps the qualifier in the *type* (which migrates
  independently); across a volatile global, a volatile pointer and a volatile struct member,
  ESBMC emits no `dropping 'volatile'` warning at all. Neither engine models a volatile read as
  nondet-per-read, so two consecutive reads agree on both — `cbmc_volatile_reads`,
  `cbmc_volatile_shapes`.
- **`is_weak` does fire, and dropping it is still harmless — including in the case this note
  flagged as risky.** The concern was "a later link stage (e.g. the additions boilerplate)
  overriding a weak definition". Constructed exactly that: a program defining
  `__attribute__((weak)) size_t strlen(...)` returning 99, which the additions also supply.
  Both engines resolve to the **program's** weak definition — CBMC reports `n == 99` SUCCESS /
  `n == 3` FAILURE and ESBMC matches claim for claim, while emitting
  `dropping 'weak' on symbol strlen`. goto-cc has already baked the resolution into the binary,
  so the flag carries no information ESBMC needs. `cbmc_weak_override{,_fail}`.
- `is_property` — CBMC-internal assertion bookkeeping, no ESBMC counterpart needed.

### 4.6 Contracts subsystem (Phase 4) — 🟢 verdict parity across every shape measured
`__CPROVER_contracts_*` (requires/ensures/assigns/frees, `is_fresh`, object/write sets) is a
whole subsystem. ESBMC has its own contracts (`src/goto-programs/contracts/`, including native
`is_fresh` handling — `contracts.cpp::is_fresh_function`); the work is to bridge CBMC's encoding
onto it rather than re-implement.

**Concrete state (probed 2026-07-18, `goto-instrument --enforce-contract` /
`--replace-call-with-contract` on `goto-cc` C).** A contract-instrumented CBMC binary **loads
and reaches a verdict on the `--binary` path without crashing** — the anonymous-aggregate
resolution (§4.3) and the existing expression coverage carry it through. `requires`/`ensures`
lower to `ASSUME`/`ASSERT` (`// Assume requires clause` / `// Check ensures clause`) and are
executed; the only load-time noise is a benign `dropping 'property' on symbol contract::<fn>`
(§4.5 — `is_property` has no ESBMC counterpart, harmless).

**The concrete gap is the contract *library*, not the encoding.** CBMC does **not** serialise
the bodies of its contract-runtime functions into the `.goto` — `__CPROVER_enforce_requires_is_fresh`,
the `__CPROVER_contracts_*` helpers, and the object/write-set machinery are **re-linked from
CBMC's own contracts library at analysis time** (verified: the function is *called* in the
instrumented body and its body is visible under `cbmc --show-goto-functions`, but the reader
finds **zero serialised instructions** for it — exactly the libm/libc situation of §4.8, one
subsystem up). So ESBMC saw `__CPROVER_enforce_requires_is_fresh` as a **bodyless external
returning nondet**. Calling that "sound but imprecise" — as this section did until 2026-08-30
— was **wrong in one direction**: dropping the requires *assumption* only widens the checked
behaviour, but the same call is what **allocates** the fresh object and writes its address
through `&p`, and losing that leaves `p` unconstrained. Measured with `cbmc`/`goto-cc` 6.5.0 on
`int read_first(int *p) __CPROVER_requires(__CPROVER_is_fresh(p, sizeof(int)))`: CBMC
`0 of 21 failed` / SUCCESSFUL, ESBMC `2 of 5 properties failed` / FAILED on
*"dereference failure: Incorrect alignment when accessing data object"*. A dropped precondition
over a pointer manufactures a **false alarm** — a parity defect, not imprecision.

**Closed for the `requires` direction (PR #7405).** `cbmc_adapter.cpp::fix_builtin_call`
retargets the 3-argument `__CPROVER_enforce_requires_is_fresh(&p, n, map)` to the additions'
2-argument `__cbmc_is_fresh_impl(&p, n)`, which mallocs `n` bytes, assumes non-null and writes
through — the `memcpy`-family retarget pattern of §4.8. The bridge is deliberately *not* named
`__ESBMC_*`: symex routes every `c:@F@__ESBMC*` callee to `run_intrinsic`, which `abort()`s on
a name it does not know. CBMC's third argument is the memory map it threads through to state
separation between two `is_fresh`'d pointers; that is dropped.

**Closed for the `replace`/`ensures` direction too (PR #7407).** CBMC splits `is_fresh` four
ways, and only the two **assume**-side variants may be bridged: `enforce_requires` and
`replace_ensures` both state something the verifier is entitled to take for granted, so both
allocate. Their **check**-side counterparts — `enforce_ensures` ("did the body really return
something fresh?") and `replace_requires` ("did the caller really pass something fresh?") —
stay bodyless deliberately: satisfying them by allocating would mask the very violation they
exist to catch.

Still open in `is_fresh`, now measured rather than guessed:

- **`is_fresh` in an `ensures` under `--enforce-contract` discriminates nothing.** The
  bodyless `__CPROVER_enforce_ensures_is_fresh` returns nondet and the following `ASSERT` can
  always pick false, so `Check ensures clause` FAILS whatever the body does. CBMC's own check,
  measured on 6.5.0 rather than assumed — an earlier revision of this section asserted a CBMC
  verdict that had not been run, and got it backwards:

  | body, `__CPROVER_ensures(__CPROVER_is_fresh(ret, n))` | CBMC | ESBMC |
  |---|---|---|
  | `return malloc(sizeof(int))` | FAILED — `malloc` may return NULL | FAILED |
  | `return &static_obj` (n = 4) | **SUCCESSFUL** | FAILED |
  | `return 0` | FAILED | FAILED |
  | `return &static_obj` with n = 1000 | FAILED — the check *is* size-sensitive | FAILED |

  So CBMC accepts a static object as "fresh" but does enforce the extent. **Closed (PR #7416)**
  by a check-side bridge `__cbmc_is_fresh_check_impl` — the mirror of the assume-side one,
  reporting whether the pointer already denotes an object that big and deliberately never
  allocating, since satisfying a check-side variant by allocating would mask the violation it
  exists to catch. It serves `__CPROVER_enforce_ensures_is_fresh` and
  `__CPROVER_replace_requires_is_fresh`; all four rows above now agree with CBMC.

  Two things this turned up. **The check-side variants take the pointer by value**
  (`f((void *)tmp_cc, 4)`), not by address like the assume-side ones (`f(&(void *)tmp, 4, map)`)
  — reusing the by-address signature made the bridge dereference a pointer value, which showed
  up as a spurious out-of-bounds inside the bridge itself. And the bridge only started
  discriminating once a **latent `object_size` gap** was fixed: for a `void *` to a *non-array*
  object the intrinsic fell back to the pointer's subtype, so every scalar reached through a
  `void *` reported the unknown-size fallback. `__CPROVER_OBJECT_SIZE(&scalar_static)` failed
  where CBMC proves it — the `object_size` tests all used arrays and missed it
  (`cbmc_object_size_scalar` now covers it).
- **Separation** between two `is_fresh`'d pointers is unmodelled but not currently a
  divergence: the bridge mallocs per call, so two pointers are distinct by construction, and
  `requires(is_fresh(p)) + requires(is_fresh(q)) + assigns(*p, *q)` verifies SUCCESSFUL on
  both engines. The bridge is to synthesise or
retarget these onto ESBMC's native `is_fresh`/contracts machinery (the additions-boilerplate
mechanism of §4.8, or a direct `c:@F@__ESBMC_is_fresh` retarget like the `memcpy` family). **The "missing local oracle" recorded here until 2026-08-30 was wrong.** Re-measured
with `cbmc`/`goto-cc` **6.5.0**: a deliberately violated `ensures` under bare
`goto-instrument --enforce-contract` fires normally (`1 of 3 failed` / FAILED), so
enforcement parity *can* be validated locally. Six shapes now measured, and ESBMC agrees with
CBMC on every one — `ensures` enforce (SUCCESSFUL and FAILED), `--replace-call-with-contract`
in both directions (the caller really does use the `ensures`: its assertion is checked, and
its negation fails), an undeclared write against an `assigns` clause (both name
*"Check that g is assignable"*), and a composite `requires(is_fresh) + assigns + ensures`
(`0 of 17` / `0 of 13`, both SUCCESSFUL). Five of these are pinned by
`regression/goto-transcoder/cbmc_contract_{ensures,replace}{,_fail}` and
`cbmc_contract_assigns_fail`; the composite needs the `is_fresh` bridge above.

What is genuinely open is narrower than this section implied: **separation** between two
`is_fresh`'d pointers (CBMC's memory-map argument is dropped by the bridge), `is_fresh` in an
`ensures` clause, and the `__CPROVER_contracts_*` object/write-set helpers beyond the
`assigns` checks measured above.

**Status 2026-08-30: every contract shape probed now matches CBMC**, and each is pinned in
`regression/goto-transcoder/`. The `is_fresh` bridges closed the unserialised-library gap in
both directions (assume side and check side); the rest needed no bridge at all, only the
`object_size` extent fix that the write-set checks depend on.

| shape | pinned as |
|---|---|
| `requires(is_fresh)` / `ensures(is_fresh)`, enforce and replace | `cbmc_contract_is_fresh*`, `cbmc_ensures_fresh_*` |
| `ensures` scalar, enforce and `--replace-call-with-contract` | `cbmc_contract_{ensures,replace}*` |
| `assigns` — plain lvalue, `object_whole`, `object_upto`, a global | `cbmc_contract_{frees,object_upto,global_assigns}*`, `cbmc_expr_*` |
| `frees` | `cbmc_contract_frees` |
| `__CPROVER_old` in an `ensures` | `cbmc_contract_old{,_fail}` |
| `--apply-loop-contracts` loop invariants | `cbmc_loop_invariant{,_fail}` |
| a contract calling a contracted callee (nested) | `cbmc_contract_nested{,_fail}` |

What remains open is narrow and named above: separation between two `is_fresh`'d pointers is
unmodelled (CBMC's memory-map argument is dropped, and it is not currently a divergence), and
the `__CPROVER_contracts_*` helpers beyond the `assigns`/`frees` checks measured here have not
been exercised.

### 4.7 Versioning & robustness (Phase 5) — 🔶 malformed-input recovery landed
Only CBMC binary **version 6** is accepted (a wrong version, like a non-magic header, is
already a clean `log_error` + `return true`). The low-level reader no longer `abort()`s on
malformed input: an over-wide varint (>32 bits), an over-long varint (>64 shift bits), and an
unterminated irep now set a `cbmc_irep_readert::failed()` flag that short-circuits the rest of
the parse (subsequent reads no-op, the S/N/C child loops stop) and surfaces through
`parse_cbmc_goto`'s bool return as a recoverable error rather than crashing the whole process
(PR #5811). Pinned by unit tests for each malformed shape plus a truncated-binary parse.
The symbol/function/instruction table counts are also bounded against the bytes left in the
stream before `reserve()` runs — each element is ≥1 byte, so a count larger than the remaining
input is corrupt and rejected rather than driving a multi-gigabyte allocation or a
multi-billion-iteration spin (PR #5812).

**Version rejection verified, 2026-08-30 (PR #7419).** Patching the version varint of a good
binary to 0, 5 and 7 each produces `unsupported CBMC goto-binary version N (only 6 is
supported)` and exit 6 — no crash. `cbmc_bad_version` pins it. Accepting versions other than 6
still cannot be *validated* locally: cbmc 6.5.0 is the only CBMC here and it emits v6, so
there is no v5 or v7 binary to adapt. That needs a second CBMC build.

**Two malformed-input crashes found by sweeping and fixed (PR #7419).** The hardening above
covered over-wide varints and implausible counts, but not a stream that simply *ends*:

- `read_word`'s `while (in.good())` loop exited at EOF **without setting `failed_`**, returning
  the partial value. A truncated binary therefore parsed into ireps with no id, and
  `migrate_expr` `abort()`ed on them ("migrate expr failed"). Truncating one 6.7 kB binary at
  183 offsets aborted at 2 of them; it now fails cleanly at all 183.
- `migrate_expr`'s fallback `abort()`ed where `migrate_type0` beside it *throws*. An id it does
  not know is reachable from external input — a corrupted binary carries any bytes it likes —
  and `create_goto_program`'s handler turns a throw into a graceful error exit, whereas an
  abort is indistinguishable from an ESBMC crash. Flipping three random bytes killed 1 run in
  40; 60 runs now produce no signal.

**The same sweep on the *native* reader found three more, fixed in PR #7420.** The CBMC reader
had been hardened; `irep_serialization.cpp`, which every `--binary` read of ESBMC's own format
goes through (including goto-transcoder's Rust output), had not:

- `read_string` assigned `in.get()` — an `int` — to a `char`, so EOF (-1) narrowed to an
  ordinary character and never matched the terminator. On a truncated stream the loop never
  ended, doubling `read_buffer` until the process died: a **hang**, not a diagnostic.
- `read_long` returned a partial word at EOF with nothing set, so counts and ids no longer
  described the file. It now leaves the stream failed.
- `read_irep` and `reference_convert` `abort()`ed on "irep not terminated" and a forward
  reference — both statements about the *input*, both routine on a truncated file. They throw,
  which `read_goto_binary`'s caller turns into a graceful error exit.

Measured on a 15.8 kB native binary: **300 truncation offsets, previously hangs and 76 aborts,
now zero of either** (`native_truncated` pins one). Corrupted — as opposed to truncated — native input is closed too (PR #7421). All four residual
failures had one cause: `read_string_ref` sized its table with `1 + id * 2` in **32-bit**
arithmetic, so a corrupted id of `0x80000000` wrapped to `resize(1)` and the very next index
ran off the end of the map. Guarded the way the CBMC reader guards counts — an id is a dense
counter and each new one costs at least a byte, so an id past the end of the file is corrupt —
and the growth is now computed in `size_t` for the case where the stream is not seekable and
the guard declines to guess. 140 corrupted binaries (3- and 8-byte flips) and 300 truncation
offsets now produce no hang and no signal; `native_bad_string_id` pins it.

**The sweep is now a script: `scripts/fuzz_goto_binary.py`.** It truncates a goto-binary at
every Nth byte and flips random bytes, and reports any run that hangs or dies from a signal.
Both readers parse untrusted input, so a malformed file must produce a diagnostic — never a
crash, never an unbounded loop. Current status, 2026-08-30: **597 malformed inputs across a
native pair, a plain CBMC binary and a contract-instrumented one, zero bad.** The script is
self-checking in the sense that matters: reverting any of the five fixes above makes it report
again (verified against the `read_string` EOF fix, which brings the hangs straight back).

Worth running against a *new* input shape rather than only re-running it: every defect it found
came from a shape not previously fed to the reader, not from more iterations of the same one.

**Still open:** multi-version tolerance (accept/adapt versions other than 6). One level up from
the irep layer — the symbol-table and function-table loops in `read_bin_goto_object.cpp` —
was swept and is clean: corrupted counts (`0xffffffff`, `0x00ffffff`, `0xffff`) all fail in
under a second, because the irep layer beneath now stops at the first bad record. The
`assert(count == 0)` there is an invariant on ESBMC's *own* bundled libraries, read from
`.rodata` by `cprover_library.cpp`, not on user input — correctly an assert.

### 4.8 Builtin-call rewrites (malloc, libm, ...) never reach CBMC-sourced GOTO (Phase 2) — 🔶 `malloc`/`sqrtf`/`alloca`/`free`/`fabsf`/`realloc`/`nearbyint`/`fma` landed, family audit still open
Distinct from §4.4 (expression-id coverage): this is about **instruction-level
FUNCTION_CALL targets**, not expression ireps. ESBMC's own C frontend never emits a real
`malloc`/`sqrtf` function call at all — it recognises these calls **syntactically** and
rewrites them at conversion time: `sqrtf`/`sqrt`/`sqrtl` at AST-adjust time
(`clang_c_adjust_expr.cpp`, `compare_float_suffix`), `malloc`/`alloca` at
AST-to-GOTO-lowering time (`goto-programs/builtin_functions.cpp::do_mem`, during
`goto_convert`). CBMC binaries never go through either pass — `read_cbmc_goto_object`
builds `goto_programt` directly from the already-GOTO-shaped CBMC irep via
`goto_program_irep.cpp::convert()`, a mechanical 1:1 translator with no builtin
recognition — so these calls previously surfaced as bodyless externals at symex time,
returning unconstrained nondet and diverging from CBMC's verdict.

**Fixed**: `cbmc_adapter.cpp::fix_builtin_call`, called from `instruction_to_esbmc_irep`
before the generic FUNCTION_CALL handling runs, recognises `malloc` and `sqrtf`/`sqrt`/
`sqrtl` by callee name and rewrites the instruction's `code` from a `function_call`
statement into the `assign` shape the native pipeline would have produced — a
`side_effect_exprt("malloc", ...)` (mirroring `do_mem`'s own char-element-type fallback,
sound since `sizeof(T)` is always pre-folded to a byte count by the time a `.goto` file
exists) or an `ieee_sqrt` expression respectively. The instruction's own `typeid` is
overridden to `ASSIGN` to match (§4.1's shared numbering means `13` is the same value on
both sides). All six `malloc`/pointer verdict-parity probes and two `sqrtf` probes built
during this work now match CBMC exactly (`cbmc_malloc`, `cbmc_malloc_fail`,
`cbmc_malloc_large`, `cbmc_ptr_decl`, `cbmc_sqrtf`, `cbmc_sqrtf_fail`).

Two further bugs surfaced and were fixed along the way, both real independent of this
rewrite mechanism itself:
- **Dangling reference**: the first `fix_builtin_call` draft held `const irept &lhs`/
  `args` referencing into `code.get_sub()`, then called `code.get_sub().clear()` before
  reading them — UB that "worked" for small constants and segfaulted for others purely by
  luck of allocator reuse. Fixed by copying out (`const irept lhs = sub[0];` etc.) before
  any mutation.
- **Comment fields skip `fix_expression`**: `fix_expression` only ever recurses into
  `get_sub()`/`get_named_sub()`, never `get_comments()` — so a constant embedded directly
  in `#size` (needed for the malloc `side_effect_exprt`) never got its hex→binary
  normalisation, and `migrate_expr` downstream silently computed the wrong array size from
  the raw hex string. This produced correct-looking-but-wrong dereference bounds, not a
  crash — the value `4` happened to be short enough to not visibly break, `100` didn't.
  Fixed by calling `fix_expression` explicitly on the copy embedded in `#size` before use.

**`alloca` — ✅ landed (PR #5793).** CBMC emits `alloca` as a *bodyless* `__builtin_alloca`
`FUNCTION_CALL` external, so ESBMC returned nondet and a *valid* alloca use reported `FAILED`
where CBMC says `SUCCESSFUL`. `alloca` is byte-for-byte the same allocation as `malloc` bar
the statement string, so `build_malloc_rhs` was parametrised into `build_mem_rhs(lhs, args,
statement)` and shared; `fix_builtin_call` rewrites `alloca`/`__builtin_alloca` into the
`side_effect("alloca")` ASSIGN `do_mem(is_malloc=false)` produces (`migrate_expr` →
`sideeffect2t` allockind `alloca` → `symex_alloca`, automatic storage freed on function
return). Tests `cbmc_alloca` (valid, SUCCESSFUL) / `cbmc_alloca_fail` (out-of-bounds, FAILED).

**`free` — ✅ landed (PR #5792).** Unlike the value-returning builtins, CBMC emits `free`
as a *bodyless* `FUNCTION_CALL` external (it inlines its own `<builtin-library-free>` model,
but the callee reaches the adapter as an undefined `free` symbol), so ESBMC returned nondet
and silently dropped the deallocation — **missing use-after-free and double-free** on
CBMC-sourced GOTO (`SUCCESSFUL` where CBMC says `FAILED`). `fix_builtin_call` now rewrites it
into the OTHER-instruction `free` codet `goto_convertt::do_free` produces (`migrate_expr` →
`code_free2t` → `symex_free`, the real deallocation). `free` differs from malloc/sqrt: it has
a **nil lhs** (void return) and maps to **OTHER (4)**, not ASSIGN (13), so it is handled
before the nil-lhs guard and the caller derives the instruction type from the rewritten
statement. Tests `cbmc_free` (clean, SUCCESSFUL) / `cbmc_free_fail` (use-after-free, FAILED);
double-free also verified against CBMC.

**`fabsf` — ✅ landed (PR #5789).** `fabsf`/`fabs`/`fabsl` are rewritten to ESBMC's native
`abs` expr — the same shape `clang_c_adjust_expr.cpp` builds for a syntactically-recognised
call; `migrate_expr`'s abs handler reads `op0()`, so `abs` is added to `fix_expression`'s
operand-wrap set for the argument to reach it.

**Integer abs family `abs`/`labs`/`llabs`/`imaxabs` (+`__builtin_` spellings) — ✅ landed.**
The integer counterpart of `fabsf`: CBMC emits these as bodyless `FUNCTION_CALL` externals
too, so ESBMC returned nondet and a valid `abs(-7)==7` reported `FAILED` where CBMC says
`SUCCESSFUL`. The native `abs` expr is type-agnostic (`build_unary_fp_rhs` takes the lhs
type), so the same rewrite the float family uses covers integer abs unchanged — just extend
the callee match. Tests `cbmc_abs`/`_fail` (int) and `cbmc_llabs` (64-bit-typed), dual-solver.
While building these, discovered a **pre-existing, abs-independent 64-bit-constant truncation
bug**: `__CPROVER_assume(x == -5000000000LL); assert(x < 0)` returns `FAILED` under ESBMC vs
`SUCCESSFUL` under CBMC — the 64-bit constant is truncated to its low 32 bits and
zero-extended (`fix_expression`'s constant rewrite / `hex_to_bin32` is 32-bit-only; roadmap
§4.3, §7). The abs tests deliberately use values inside 2^31 to avoid conflating the two;
the constant bug is tracked as a separate follow-up.

**`realloc` — ✅ landed (PR #5794).** CBMC emits `realloc` as a *bodyless* `FUNCTION_CALL`
external, so ESBMC returned nondet and a *valid* realloc use reported `FAILED` where CBMC
says `SUCCESSFUL`. More involved than the rest of the family: `do_realloc` produces a
`(ptr == NULL) ? malloc(size) : realloc(ptr)` conditional, not a single side-effect.
`build_realloc_rhs` reconstructs that `if_exprt` at irep level — malloc branch reuses
`build_mem_rhs`, realloc branch is a `side_effect("realloc", ptr)` with the byte size in
`#size` (`migrate_expr` → `sideeffect2t` allockind `realloc` → `symex_realloc`). The null
guard is load-bearing: `symex_realloc` assumes a live source object, so `realloc(NULL, …)`
must route through malloc. Verified against CBMC on valid-grow, out-of-bounds, data
preservation, and `realloc(NULL,n)`. Tests `cbmc_realloc` / `cbmc_realloc_fail`.

**`nearbyint` / `fma` — ✅ landed (PR #5796).** Both are emitted by CBMC as bodyless
`FUNCTION_CALL` externals but — unlike `ceilf`/`floorf`/`truncf`/`roundf` — have native expr
forms `migrate_expr` computes concretely: `nearbyint`/`nearbyintf`/`nearbyintl` → the
`nearbyint` expr, `fma`/`fmaf`/`fmal` → `ieee_fma`. Both default the rounding mode to
`c:@__ESBMC_rounding_mode` like `ieee_sqrt`. `build_sqrt_rhs` was generalised to
`build_unary_fp_rhs(lhs, args, id)` (shared by sqrt, nearbyint, and abs) and `ieee_fma` added
to the operand-wrap set. Tests `cbmc_nearbyint`/`cbmc_fma` (+ `_fail`), all dyadic values.

**`memcpy` / `memset` / `memmove` — ✅ landed.** Distinct from the value-returning builtins above:
CBMC inlines a `<builtin-library-memcpy>` (etc.) body that performs the copy via `ARRAY_COPY` /
`ARRAY_REPLACE` (memset: `ARRAY_SET`) — CBMC `OTHER` instructions carrying `array_copy` /
`array_replace` / `array_set` codet statements that **ESBMC's symex has no handler for and silently
skips**, so the copy never happens and any read of the destination after the call reports a false
`FAILED` (`char d[4]; memcpy(d, "abc", 4); assert(d[0]=='a')` failed where CBMC says `SUCCESSFUL`).
Rather than teach symex those array ops, `fix_builtin_call` **retargets** the call to ESBMC's own
well-tested memory intrinsic — `memcpy` → `c:@F@__ESBMC_memcpy`, `memset` → `c:@F@__ESBMC_memset`,
`memmove` → `c:@F@__ESBMC_memmove` — by rewriting only the callee symbol's identifier: symex
dispatches any `c:@F@__ESBMC*` call to `run_intrinsic` purely by name (`symex_main.cpp`), the
3-argument signature already matches, and a nil lhs (discarded return) is fine, so the instruction
stays a `FUNCTION_CALL` (the adapter returns `false`, leaving CBMC's original instruction type).
`intrinsic_memcpy`/`memmove`/`memset` compute a constant-size copy directly but **bump to the
`__memcpy_impl`/`__memmove_impl`/`__memset_impl` byte-loop bodies** when the size or pointers are
symbolic (and, for memmove, when the regions overlap); those bodies live in ESBMC's `string.c`
operational model and are **not** in a CBMC binary, so the additions boilerplate
(`synthesize_cprover_additions`) now also references `memcpy`/`memmove`/`memset`, force-linking
them. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_memcpy` (full 4-byte copy),
`cbmc_memset` (fill), `cbmc_memmove` (overlapping `memmove(a+1, a, 4)`), all `SUCCESSFUL`, and
`cbmc_memcpy_fail` (`dst[0] == 'z'` after copying `'a'`) `FAILED`. A symbolic-size copy verifies to
CBMC's verdict too, but takes the byte-loop path and so needs an `--unwind` bound like any other
symbolic-length loop — unchanged from ESBMC's native `memcpy` semantics.

**`memcmp` — ✅ landed.** Unlike memcpy/memset/memmove (which reach ESBMC as unexecutable
`ARRAY_*` OTHER-instructions), CBMC emits `memcmp` as a **bodyless external returning nondet**,
so a valid comparison — `char a[4]="abc",b[4]="abc"; assert(memcmp(a,b,4)==0)` — reported a false
`FAILED` where CBMC says `SUCCESSFUL`. The fix is the same retarget: `fix_builtin_call` rewrites the
callee identifier to `c:@F@__ESBMC_memcmp`, ESBMC's own memcmp intrinsic (`intrinsic_memcmp`,
`symex_main.cpp` dispatches it by name; the 3-argument `s1/s2/n` signature already matches), and the
additions boilerplate references `memcmp` so `string.c`'s body — which takes `&__memcmp_impl` — force-links
the byte-loop fallback `intrinsic_memcmp` bumps to for a symbolic length. Verdict parity with CBMC,
dual-solver (Bitwuzla + Z3): `cbmc_memcmp` (equal buffers, and `<`/`>` sign on a one-byte difference)
`SUCCESSFUL`, a symbolic-length `memcmp(a,b,n)` with `n<=7` also `SUCCESSFUL` (exercising the
`__memcmp_impl` fallback), and `cbmc_memcmp_fail` (differing bytes asserted equal) `FAILED`.

**`__builtin_nan` / `__builtin_nanf` — ✅ landed.** CBMC provides a bodied
`<builtin-library-__builtin_nan>` model that returns `floatbv_div(0, 0, __CPROVER_rounding_mode)`
(i.e. `0.0/0.0`, a quiet NaN), but that body does not survive the reader/adapter (its
`floatbv_div` flattened-IEEE node has no `migrate_expr` handler), so the function reaches symex
as a **bodyless external returning nondet** — and `double d = __builtin_nan(""); assert(d != d)`
reported a false `FAILED` (nondet `d` may equal itself) where CBMC says `SUCCESSFUL`. `fix_builtin_call`
now rewrites the call into `lhs = ieee_div(0.0, 0.0)` — mirroring CBMC's own body exactly, using an
id already in the operand-wrap set that migrates and defaults its rounding mode like the rest of the
`ieee_*` family. The NaN-payload string argument is ignored (it does not affect NaN-ness, and ESBMC's
own C frontend likewise folds `__builtin_nan` to a constant NaN without dereferencing it).
Deliberately restricted to `double`/`float`: **CBMC 6.5.0 does not model `__builtin_nanl` as a NaN**
(its result compares equal to itself, so `x != x` is `FALSE` — CBMC itself reports `FAILED`), so
`nanl` is left as a bodyless external, whose nondet return already yields the same `FAILED` verdict,
preserving parity rather than manufacturing a divergence. Verdict parity with CBMC, dual-solver
(Bitwuzla + Z3): `cbmc_nan` (`d != d` and `f != f` both SUCCESSFUL) and `cbmc_nan_fail`
(`d == 0.0` FAILED — a NaN equals nothing, confirming a real NaN, not just an unconstrained value).

**`__builtin_huge_val{,f,l}` / `__builtin_inf{,f,l}` — ✅ landed.** CBMC provides bodied
`<builtin-library-*>` models for these positive-infinity builtins, but the bodies do not survive
the reader/adapter (their flattened `floatbv` nodes have no `migrate_expr` handler), so each reaches
symex as a **bodyless external returning nondet** — and `double d = __builtin_huge_val(); assert(d > 1e30)`
reported a false `FAILED` where CBMC says `SUCCESSFUL`. `fix_builtin_call` now rewrites the call into a
direct +∞ `floatbv` **constant** — sign 0, exponent all ones, mantissa 0 — emitted as the full-width
binary bit pattern (`fix_expression`'s constant branch leaves an already-width-length string
unchanged), so it is correct for **every** width including the 128-bit `long double` (binary128),
unlike a 64-bit literal. Unlike `nanl` (§4.4, which CBMC does *not* model as a NaN), CBMC models the
long-double `huge_vall`/`infl` as genuine +∞, so those are handled too. `__builtin_inf` (double, no
suffix) is folded to a constant by CBMC and never reaches the adapter as a call — it is matched for
uniformity and is harmless. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_inf` pins the
result to +∞ precisely via `x > 0 && x == x + 1` (the only finite-rejecting, sign-checking identity)
across `double`/`float`/`long double`, and `cbmc_inf_fail` (`d == 0.0` ⇒ FAILED).

**Still open**: `malloc`, `sqrtf`/`sqrt`/`sqrtl`, `alloca`/`__builtin_alloca`, `free`,
`fabsf`/`fabs`/`fabsl`, `realloc`, `nearbyint`, and `fma` are recognised — the
malloc/free/alloca/realloc allocation family is now complete. The `printf`-family
`goto_convertt::do_*` special-cases looked like the same class of gap — `fix_builtin_call`
already dispatches on callee name, so extending it would be additive — but **measuring first
(2026-08-30) shows the item does not serve verdict parity, which is this document's goal.**

- `printf` already agrees: both engines carry it through with no bodyless-callee warning, and
  an assertion either side of the call holds in both (`cbmc_printf{,_fail}`).
- `sprintf` and `snprintf` are **bodyless in CBMC 6.5.0 too** — `[main.no-body.sprintf] no body
  for callee sprintf: FAILURE` — so both engines fail `n == 2` and `buf[0] == '4'` for the same
  reason. There is no divergence to close.

Wiring ESBMC's `do_printf` family onto the `--binary` path would therefore make ESBMC *more
precise than CBMC*, and would show up in the corpus as a **new** SUCCESSFUL-vs-FAILED
mismatch rather than as a fix. That may still be worth doing for ESBMC's own sake, but it is
not a CPROVER-parity item and should not be tracked here as one. `ceilf`/`floorf`/`truncf`/`roundf` are
**out of shape** — they have no native expr form and route through the libm C operational
model as bodied functions, a distinct mechanism.

**`ceil`/`floor`/`trunc`/`round` (+`f`/`l`) — ✅ landed (PR #5814), via that distinct
mechanism.** CBMC emits them as bodyless `FUNCTION_CALL` externals under their plain names
(`ceil`); ESBMC's operational-model bodies (`libm/{ceil,floor,round,trunc}.c`) exist but are
linked by `add_cprover_library` under the C-frontend-mangled id (`c:@F@ceil`), and the
additions boilerplate referenced nothing so they weren't linked at all — so ESBMC returned
nondet and a valid `ceil(2.3)==3.0` reported `FAILED` where CBMC says `SUCCESSFUL`. Fixed in
`parseoptions/goto_program.cpp`: the additions boilerplate now takes the addresses of the twelve
functions (forcing `add_cprover_library` to link their bodies), and `link_cbmc_libm_bodies`
copies each bodied `c:@F@name`'s body **and type** onto the bodyless plain-named declaration
after the binary loads — `argument_assignments` binds actual args via the copied type's
parameter names, which match the copied body (`goto-symex/symex_function.cpp`). Verdict parity
tested both directions (`cbmc_ceil`/`cbmc_ceil_fail`, `cbmc_round`/`cbmc_round_fail`); the
failing cases confirm the body is really computed (e.g. `round(2.5)==3.0`), not nondet. This
is the reusable path for any bodyless libm/libc external CBMC references; extend the name list
as the corpus grows.

**Extended (PR #5815) to `copysign`/`fmin`/`fmax`/`fdim` (+`f`/`l`)** — the other *exact-result*
libm functions whose operational-model bodies match CBMC's verdict. Deliberately excludes
transcendentals (`sin`/`cos`/`exp`/`log`/`pow`, ...), whose approximations differ between the two
tools, and `fmod`, whose CBMC model is itself nondet (a precise ESBMC body would diverge in the
over-approximation direction). Tests `cbmc_copysign`/`_fail`, `cbmc_fmax`/`_fail`.

**Extended (PR #6039) to `modf`/`modff`/`modfl`** — another *exact-result* libm function,
distinguished from the rest of the bridged family by an **out-parameter**: `modf(value, iptr)`
splits `value` into its integer part (written through `iptr`) and its returned fractional part,
with no rounding. CBMC models it precisely (`modf(3.75, &ip)` ⇒ `ip == 3.0`, return `0.75`),
but ESBMC saw the CBMC binary's plain-named `modf` as a **bodyless external returning nondet**,
so a valid split reported a false `FAILED` where CBMC says `SUCCESSFUL`. The bridge mechanism is
width- and signature-agnostic — it copies the bodied `c:@F@modf`'s body **and type** onto the
bodyless declaration, and `argument_assignments` binds the `double` and `double *` actuals by the
copied type's parameter names — so the pointer out-param needs no special handling beyond adding
the three names to the `libm[]` list and their addresses to the additions boilerplate (which
force-links the operational-model body, itself defined via truncate-toward-zero `nearbyint` +
`copysign` in `libm/modf.c`). Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), across all
three widths (`cbmc_modf` SUCCESSFUL) and a wrong-fraction negative (`cbmc_modf_fail`:
`modf(3.75,…) == 0.5` ⇒ FAILED, confirming the split is really computed, not vacuously passed).

**Extended (PR #6041) to `rint`/`rintf`/`rintl`** — round-to-nearest-integer, the last of the
*exact-result* libm functions the corpus exercises. Unlike `modf` (which forces round-toward-zero
internally), `rint` rounds under the **ambient** rounding mode; ESBMC's operational-model body
(`libm/rint.c`) is `nearbyint(f)`, whose floatbv encoding honours `__ESBMC_rounding_mode`. On the
CBMC binary the plain-named `rint` was a **bodyless external returning nondet**, so a valid
`rint(2.5) == 2.0` reported a false `FAILED` where CBMC verifies `SUCCESSFUL`. Same one-line bridge
as `modf` (three names into the `libm[]` list + the additions boilerplate). The `--binary` path's
default rounding mode is round-to-nearest-even, matching CBMC: verified across the round-half-to-even
ties `rint(2.5) == 2.0` and `rint(3.5) == 4.0` (not 3.0/4.0 under a naive round-half-up), dual-solver
(Bitwuzla + Z3), all three widths (`cbmc_rint` SUCCESSFUL), plus a wrong-tie negative (`cbmc_rint_fail`:
`rint(2.5) == 3.0` ⇒ FAILED). `lrint`/`llrint` (integer-returning) already match CBMC and are left
as-is. This closes the exact-result libm bridge family.

**Generalised (PR #6045) to the libc string family: `strlen`/`strcmp`/`strncmp`.** The bridge is not
libm-specific — it copies any bodied `c:@F@name` onto its bodyless plain-named counterpart — so it
extends verbatim to the string.h query functions, which CBMC likewise emits as **bodyless externals
returning nondet** (`strlen("hello")` reported a false `FAILED` where CBMC says `SUCCESSFUL`).
`link_cbmc_libm_bodies` was renamed to `link_cbmc_libc_bodies` and the three names added to its list
and the additions boilerplate. The one behavioural difference from the libm entries: ESBMC's
`strlen`/`strcmp`/`strncmp` operational-model bodies (`libc/string.c`) are **byte loops**, not
straight-line, so a call reaching them must be given an `--unwind` bound like any other loop —
unchanged from ESBMC's native string semantics, and the same requirement the memcpy byte-loop path
already carries. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), `--unwind 8`: `cbmc_strlen`
(incl. empty string), `cbmc_strcmp` (equal / `<` / `>`), `cbmc_strncmp` (prefix-equal vs differing)
all SUCCESSFUL, and `cbmc_strlen_fail` (`strlen("hello") == 4`) FAILED. `strcpy`/`strcat` (which write
through a destination pointer) are the same mechanism and are a natural follow-up.

**Extended (PR #6047) to the copy/search functions: `strcpy`/`strncpy`/`strcat`/`strncat`/`strchr`.**
The same `link_cbmc_libc_bodies` bridge, five more names in the list and boilerplate — no new
mechanism. These differ from the query functions only in effect: `strcpy`/`strncpy`/`strcat`/`strncat`
**write** the result through the destination pointer (the copied loop body stores each byte), and
`strchr` **returns** a pointer into the argument (or `NULL`). Both work through the bridge unchanged —
the copied body carries the writes/return, and the caller's destination buffer must simply be large
enough (out-of-bounds is caught by ESBMC's own dereference checks, as natively). Byte loops, so
`--unwind` as above. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), `--unwind 10`: `cbmc_strcpy`
(`strcpy`+`strncpy`), `cbmc_strcat` (`strcat`+`strncat`), `cbmc_strchr` (found and not-found → `NULL`)
all SUCCESSFUL, and `cbmc_strcpy_fail` (`strcpy(d,"hello"); d[0]=='x'`) FAILED. This closes the
common string.h family.

**Extended to the reverse search `strrchr`.** One more name in the `link_cbmc_libc_bodies`
list and the additions boilerplate — no new mechanism. `strrchr` returns a pointer to the
**last** occurrence of a byte (or `NULL`), the reverse-scan counterpart of `strchr`; ESBMC's
operational-model body (`libc/string.c`) implements it by repeatedly calling the already-bridged
`strchr`, so it is a byte loop and needs `--unwind` like the rest of the family. CBMC 6.8.0
models `strrchr` with a real body (it does **not** model `strstr`/`strspn`/`strcspn`/`strpbrk`/
`memchr` — those reach CBMC as `no body for callee` and are left bodyless so the nondet-return
verdict still matches CBMC, rather than bridged into a divergence). On the CBMC binary the
plain-named `strrchr` was a **bodyless external returning nondet**, so a valid
`strrchr("hello",'l') == h+3` reported a false `FAILED` where CBMC verifies `SUCCESSFUL`.
Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), `--unwind 10`: `cbmc_strrchr` (last match
`h+3` and not-found → `NULL`) SUCCESSFUL, and `cbmc_strrchr_fail` (`strrchr("hello",'l') == h+2`,
the *first* not the last match) FAILED, confirming the reverse scan is really computed.

**Extended to the FP classifier `fpclassify`.** CBMC's `<math.h>` lowers the `fpclassify(x)`
macro to a call to the width-specific internal `__fpclassifyf`/`__fpclassifyd`/`__fpclassifyl`
(chosen by argument type), which reach the adapter as **bodyless externals returning nondet**, so
a valid `fpclassify(1.0) == FP_NORMAL` reported a false `FAILED` where CBMC verifies `SUCCESSFUL`.
Same `link_cbmc_libc_bodies` bridge: ESBMC's own straight-line operational-model bodies
(`libm/fpclassify.c`, a nested `isnan`/`isinf`/`isnormal`/`== 0` ternary — **no loops, so no
`--unwind`**) are copied onto the bodyless declarations. The one wrinkle over the string family:
only `__fpclassifyd` is genuinely undeclared everywhere (glibc's `<math.h>` already exposes
`__fpclassifyf`/`__fpclassifyl` under its default feature-test macros, and macOS's declares all
three) — but since that's not guaranteed across libcs, the additions boilerplate declares all
three explicitly (`extern int __fpclassify{f,d,l}(...)`) before taking their addresses to
force-link the bodies. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_fpclassify`
pins all five classes — `FP_NORMAL`/`FP_ZERO`/`FP_INFINITE`/`FP_NAN`/`FP_SUBNORMAL` — across
`double`, plus a `float` and a `long double` normal, all `SUCCESSFUL`, and `cbmc_fpclassify_fail`
(`fpclassify(0.0) == FP_NORMAL`, where `0.0` is `FP_ZERO`) `FAILED`, confirming the classifier is
really evaluated. `signbit`/`isnan`/`isinf`/`isnormal` are handled at the expression level (§4.4),
not here — `fpclassify` is the one classifier that lowers to a real libc call.

**Extended to the `<ctype.h>` character classifiers and case-mappers:
`isalnum`/`isalpha`/`isblank`/`iscntrl`/`isdigit`/`isgraph`/`islower`/`isprint`/`ispunct`/
`isspace`/`isupper`/`isxdigit`/`tolower`/`toupper` (all 14).** A C program compiled with
`goto-cc` — the general-interop consumer (§1.2), not the Kani front — that declares a ctype
function by prototype emits a **bodyless external returning nondet** for it, so a valid
`isdigit('5') != 0` reported a false `FAILED` where CBMC (which models the whole family)
verifies `SUCCESSFUL`. Same `link_cbmc_libc_bodies` bridge, 14 more names in the list and the
additions boilerplate: ESBMC's operational-model bodies (`ctype.c`) are straight-line ASCII
range/comparison checks — **no loops, so no `--unwind`** — copied onto the bodyless
declarations. ESBMC's ASCII-locale model agrees with CBMC's over the exercised inputs; the two
could in principle diverge only on non-ASCII / locale-dependent bytes, which neither models
distinctly. Verdict parity with CBMC, dual-solver (Bitwuzla + Z3): `cbmc_ctype` exercises all
14 (each classifier a member + non-member pair, `tolower`/`toupper` a mapped + unmapped pair,
and a symbolic `tolower(toupper(c)) == c` round-trip over `c ∈ [a,z]`) `SUCCESSFUL`, and
`cbmc_ctype_fail` (`toupper('a') == 'B'`) `FAILED`, confirming the mapping is really computed.
The macOS-`goto-cc` `<ctype.h>` *macro* form (`__istype`/`__isctype` over a `_DefaultRuneLocale`
rune table) is a distinct, locale-table shape neither tool models deterministically and is out of
scope here — the prototype form is what a portable C source and a Linux-glibc binary emit.

**Extended to the `<stdlib.h>` string-to-integer parsers: `atoi`/`atol`/`strtol`.** Same
`link_cbmc_libc_bodies` bridge — three more names in the list and the additions boilerplate.
CBMC emits these as **bodyless externals returning nondet**, so a valid `atoi("42") == 42`
reported a false `FAILED` where CBMC verifies `SUCCESSFUL`. ESBMC's operational-model bodies
(`stdlib.c`, a shared `ATOI_DEF`/`STRTOL_DEF` digit-accumulation loop) are **byte loops**, so a
call needs an `--unwind` bound like the string.h family. Selective, like `strrchr`: CBMC 6.8.0
models `atoi`/`atol`/`strtol` but **not** `atoll`/`strtoll` (those reach CBMC as `no body` and
are left bodyless so their nondet-return verdict still matches CBMC, rather than bridged into a
divergence). Verdict parity with CBMC, dual-solver (Bitwuzla + Z3), `--unwind 8`: `cbmc_atoi`
(`atoi` positive/negative/zero, `atol`, `strtol` base-10 and base-16 `"ff" == 255`) `SUCCESSFUL`,
and `cbmc_atoi_fail` (`atoi("42") == 43`) `FAILED`, confirming the digits are really parsed.

**Ruled out as an alternative fix** (for the remaining libm family, from the #5743
diagnosis pass): making `parseoptions/goto_program.cpp`'s `synthesize_cprover_additions`
boilerplate *call* `sqrtf` so ESBMC's normal C-frontend linking supplies a body doesn't
work — because there is no body to link (`ieee_sqrt` is an operator, not a library
function), so this produces no observable effect. Tried and reverted.

---

## 5. Phased plan

Each phase is independently shippable and gated by a concrete acceptance test.

### Phase 1 — Correct execution of straight-line + control-flow harnesses
- Build the CBMC↔ESBMC instruction-type mapping table; remove the blanket cast in
  `goto_program_irep.cpp`'s consumer path for CBMC-sourced ireps (§4.1).
- Entry-point bridging: synthesised `__ESBMC_main` dispatches into the CBMC entry (§4.2).
- **Acceptance:** `mul.goto` and the `verify-rust-std` non-contract harnesses verify with
  the same verdict as CBMC, with no manual flags.

### Phase 2 — Intrinsic & expression coverage
- Enumerate CBMC's expression/intrinsic vocabulary; add a tested mapping table; extend the
  intrinsic-call bodies (the synthesised additions) to cover them (§4.4, §4.5).
- Recognise known builtin `FUNCTION_CALL` targets (`malloc` ✅, `sqrtf` ✅, `alloca` ✅,
  `free` ✅, `fabsf` ✅, `realloc` ✅, `nearbyint` ✅, `fma` ✅, other libm still open) and
  rewrite them to their native-pipeline equivalents,
  the instruction-level counterpart to §4.4's expression-level rewriting (§4.8).
- **Acceptance:** a curated suite of single-feature CBMC binaries (pointer predicates,
  overflow, byte ops, FP rounding, builtin calls) all verify to the CBMC verdict.

### Phase 3 — Full type system
- Port/replace `Anon2Struct` to resolve `tag-#anon#...` aggregates; widen constant handling
  beyond 64 bits (§4.3).
- **Acceptance:** `mul_contract.goto` (and other contracts-library-touching binaries) load
  without rejection; struct/union/array/pointer round-trips match the reference.

### Phase 4 — Contracts
- Bridge `__CPROVER_contracts_*` onto ESBMC's contracts (§4.6).
- **Acceptance:** function-contract harnesses from `verify-rust-std` verify.

### Phase 5 — Hardening & CI
- Multi-version tolerance and recoverable errors instead of `abort()` (§4.7).
- Promote the parity harness to CI; build a CBMC-binary regression corpus (needs `goto-cc`
  in CI, as the goto-transcoder suite already requires).
- **Acceptance:** parity + regression run green in CI on every PR.

---

## 6. Validation strategy

Two oracles, used together:

1. **Reference parity (translation correctness).** `goto-transcoder/scripts/esbmc_parity.sh`
   diffs ESBMC's direct CBMC load (`--no-cprover-additions`, to compare the raw
   reader+adapter output) against the goto-transcoder convert→load path. Any divergence is a
   reader/adapter bug. This is the day-to-day signal while CBMC's own output remains the
   ground truth.
2. **Verdict parity (semantic correctness).** For binaries with assertions, compare the
   ESBMC verdict against CBMC's. This is the Phase-1+ acceptance signal.

Unit tests (`unit/goto-programs/read_cbmc_goto_object.test.cpp`) pin the low-level reader
(varint, escaping, header) and the load-into-context path so regressions are caught without
the full pipeline.

As native coverage grows, the goto-transcoder dependency in the parity loop shrinks; the end
state is CBMC-verdict parity as the sole oracle and goto-transcoder retired.

---

## 7. Risks & open questions

- **Empirical adapter rules.** Several `fix_type`/`fix_expression` rules were reverse-
  engineered from observed CBMC output ("not sure about this", "CBMC can't decide binary vs
  hex"). They must be preserved exactly while extended; the byte-identical parity gate is the
  guardrail.
- **IREP2 acceptance.** The adapter emits legacy `irept`; `migrate_expr` must accept every
  construct. CBMC-specific exprs not yet in IREP2 will surface here first.
- **Entry-point semantics.** Reconciling `__CPROVER__start`/`main` with `__ESBMC_main`/
  `c:@F@main` without breaking the native source path needs care (§4.2).
- **CI cost.** A real CBMC-binary corpus needs `goto-cc` available in CI.

---

## 8. References

- Reader / adapter: `src/goto-programs/read_cbmc_goto_object.{h,cpp}`,
  `src/goto-programs/cbmc_adapter.{h,cpp}`, `src/goto-programs/goto_binary_reader.cpp`
- Consumers reused: `src/util/symtab/symbol.cpp` (`from_irep`),
  `src/goto-programs/goto_program_irep.cpp` (`convert`)
- Additions synthesis: `src/esbmc/parseoptions/goto_program.cpp`
  (`has_cbmc_binary_input`, `synthesize_cprover_additions`), `src/c2goto/cprover_library.cpp`
- Tests: `unit/goto-programs/read_cbmc_goto_object.test.cpp`,
  `regression/goto-transcoder/`, `goto-transcoder/scripts/esbmc_parity.sh`
- Reference converter: <https://github.com/esbmc/goto-transcoder> (`adapter.rs`, `cbmc.rs`,
  `bytereader.rs`)
- Prior art: PR #2443 (CPROVER migration compatibility, commit `24d9591a62`)


# Kani support

For Rust, we have a few extra remarks.

## Overview

Analysis of 1,378 Kani benchmark tests run against ESBMC backend reveals systematic failures across 8 major issue categories. This document organizes failures into actionable umbrella issues with concrete minimal reproducer test cases.

**Statistics (baseline, pre-fix — superseded by the 2026-07-14 reassessment below):**
- Total Tests: 1,378
- Crashes (SIGSEGV rc=139): ~1,200 (87%)
- Aborts (SIGABRT rc=134): ~50 (4%)
- Successfully Parsed: ~128 (9%)

---

## Reassessment — 2026-07-14 (post UMBRELLA #1 crash-chain fixes)

The four fixes landed for UMBRELLA #1 (recursive-aggregate guard, union operand-wrap,
zero-sized union member, wide `byte_extract` reinterpret — branch
`fix/cbmc-adapter-recursive-type-overflow`) resolve a crash root cause that is **shared
across nearly all umbrellas**, not just transmute. The recursion guard in particular is the
"fundamental lowering issue" this document suspected: Rust `core`'s pervasively
self-referential aggregates overflowed the adapter's tag-inlining stack, which is the
dominant source of the 87 % rc=139 baseline.

**UMBRELLA #1 full sweep — 133 flat `core::intrinsics::verify` transmute harnesses:**
- **131 / 133 (98.5 %) crash-free** — reach a verdict with no segfault, abort, migrate/
  adapter error, or SMT sort error (the baseline was "all rc=139").
- **2 / 133 solver timeouts** (`check_transmute_slice_metadata`,
  `check_transmute_unchecked_slice_metadata` — fat-pointer / slice-metadata transmutes) at
  ESBMC `--timeout 90`; both lower to a GOTO program cleanly (~10 s), so this is solver
  performance, not a crash.
- All 131 report `VERIFICATION FAILED`; spot-checked against CBMC 6.10.0 these are Kani
  `reachability_check` coverage markers (verdict + property parity — see the UMBRELLA #1
  detail), not real assertion violations.

**All eight umbrella minimal reproducers are now crash-free** (each lowers and reaches a
verdict or a solver timeout — none crash):

| Umbrella | Minimal reproducer | Baseline | Now |
|----------|--------------------|----------|-----|
| #1 Transmute       | `check_typed_swap_u8`               | rc=139 | FAILED (CBMC parity) |
| #2 Arithmetic      | `widening_mul_u8`                   | rc=139 | FAILED (CBMC parity) |
| #3 Pointers        | `check_align_offset_u8`             | rc=139 | FAILED |
| #4 Mem swap        | `check_swap_primitive`              | rc=139 | FAILED |
| #5 Float→Int       | `checked_f32_to_int_unchecked_i8`   | rc=139 | **SUCCESSFUL** |
| #6 Collections     | `check_reverse`                     | rc=139 | FAILED |
| #7 Contracts       | `duration_checked_sub`              | rc=134 | FAILED |
| #8 Generics        | `struct_mod…transmute_arr_to_tuple` | rc=139 | crash-free (solver timeout) |

**Implication for the plan.** The crash-elimination work that dominated this roadmap
(umbrellas #1–#6 and #8 all "🔴 BROKEN / rc=139", #7 "rc=134") is, at the reproducer level,
largely **done** by these four fixes. The `verify-rust-std` / Kani front shifts from *"make
it not crash"* to three new axes:
1. **Quantify** — ✅ **done (2026-07-16)**: the global sweep of the full corpus (1,375
   harnesses) has been run against both tools; see *Global corpus sweep* below for the real
   recovered-count. The per-umbrella impact figures and the 87 % crash statistic predate the
   fixes and are supplanted by it.
2. **Verdict / property parity** — confirm ESBMC matches CBMC per-property, not just at the
   top-level verdict. ESBMC stops at the first failing property, so `--multi-property` runs
   are needed for full-set parity.
3. **Solver performance** — the residual failures are timeouts on the heaviest reinterprets
   (slice-metadata fat pointers, generic aggregate transmutes), not crashes.

The genuinely-unresolved *non-crash* gaps remain as documented: anonymous-aggregate type
names (§4.3, `mul_contract.goto`), the contracts subsystem (§4.6), and big-endian /
`byte_update` op coverage (§4.4).

**Caveat:** umbrellas #3–#8 were validated at the *minimal-reproducer* level only (one
harness each); UMBRELLA #1 (133 harnesses) and now UMBRELLA #2 (54 multiply harnesses, see
its section below) are full sweeps. The *Global corpus sweep* below now covers all of them.

---

## Global corpus sweep — 2026-07-16 (axis 1: Quantify)

Every harness in the local Kani corpus — **1,375** `.out` CBMC goto-binaries, `core` (1,373)
and `alloc` (2) — run under `esbmc --binary --function <harness>` (40 s solver cap) and
cross-checked on the **identical binary** against `cbmc --function <harness>` (CBMC 6.10.0,
30 s cap). Wall clock **84 min** at 3-way parallelism. Every harness the sweep flagged as a
crash or a mismatch was **re-run serially** to rule out OOM artefacts of parallelism: **all 79
reproduce** (76/76 crashes, 3/3 mismatches), so the numbers below are not parallelism noise.

| | Count | Note |
|---|---|---|
| **Parses (GOTO built)** | **1375 / 1375 (100 %)** | reader → adapter → migrate never fails |
| Matches CBMC — **Yes** | 1110 | **99.7 % of the 1113 both tools decided** |
| Matches CBMC — **No** | 3 | ❌ **not** alignment and **not** fixed — these are `ptr::unique`, still open; see the 2026-08-26 sweep, which resolves the baseline question below |
| Matches CBMC — **Crashes** | 76 | 53 × rc=134 abort, 23 × rc=139 segfault |
| N/A (either side timed out/errored) | 186 | ESBMC 140 timeouts; CBMC 35 timeouts + 68 errors |

**The 87 % rc=139 parse-crash baseline is gone.** No binary fails to load: all 76 crashes
occur *during verification*, after a GOTO program was built successfully. Where both tools
reach a verdict they agree 1110/1113, and **there is not a single unsound miss in the corpus**
— ESBMC never reports SUCCESSFUL where CBMC reports FAILED. (All three disagreements are
false alarms, i.e. in the safe direction, so the no-unsound-miss result is unaffected. ❌ The
claim that PR #6138 fixed them, and that a re-sweep would show 1113/1113, is **wrong** — the
2026-08-26 re-sweep still finds exactly 3, and identifies them as
`ptr::unique::verify::{check_cast, check_as_ref, check_as_mut}`, whose cause is not
alignment.)

**Per module** (Yes / No / Crashes / N/A): `ptr` 323/3/19/31 · `intrinsics` 291/0/0/22 ·
`convert` 190/0/0/0 · `num` 189/0/14/29 · `slice` 85/0/32/84 · `time` 20/0/0/4 ·
`char`+`collections`+`other` 6/0/11/12. Note `num`'s 14 crashes are all `nonzero_*`, **not**
the multiply family (UMBRELLA #2 is 54/54 clean, see its section).

**The 76 crashes reduce to three root causes**, each tightly localised — a much smaller
surface than the per-umbrella framing suggests:

| Root cause | Count | Where | Family |
|---|---|---|---|
| `ERROR: Can't construct rvalue reference to array type during dereference` (rc=134) | **41** | `slice` 32, `ptr` 7, `num` 2 | `align_offset`, `align_to`, `align_to_mut` |
| `ERROR: Bitwuzla error encountered` (rc=134) | 12 | `ptr` 12 | `non_null_check_write_unaligned_*` |
| silent segfault, no diagnostic (rc=139) | 23 | `num` 12, `other` 8, `char` 2, `collections` 1 | `nonzero_check_cmp_for_*`, `check_vecdeque_swap` |

**The 3 mismatches were one bug — object base-address alignment — and it is ✅ fixed
(2026-07-17, PR #6138).** `check_cast` / `check_as_ref` / `check_as_mut` (`ptr::non_null`)
reported a false alarm on
`misaligned pointer to reference cast: address must be a multiple of its type's alignment`
— `(unsigned long int)var_12 % 4 == 0` at `core/src/ptr/non_null.rs:469`, inside
`NonNull::<T>::as_ref`. The pointer derives from a real `u32`/`i32` object, so it is
inherently 4-byte aligned, but ESBMC left the object's base address unconstrained, making
`addr % 4` free and the assertion satisfiably-false. Precision-losing, never unsound.

**The root cause was broader than "the `--binary` path".** `smt_memspace.cpp::init_pointer_obj`
already constrained `start % alignment == 0`, but only for types carrying an explicit
`"alignment"` irep attribute — which only the clang frontend sets, for aggregates (via
`padding.cpp`) and explicit `alignas`. **Scalars were never constrained on any path**: on
master, `int x; assert((uintptr_t)&x % 4 == 0)` reports `VERIFICATION FAILED` through the
plain C frontend. The `--binary` path merely made it universal, since `padding.cpp` never
runs there. The fix constrains every object to its type's alignment (natural alignment when
no attribute is present; packed types keep alignment 1 and stay unconstrained), which
required moving `alignment()` from `clang-c-frontend/padding.cpp` into `util/` beside
`type_byte_size()` — the solver must not depend on a frontend.

**Post-fix parity is per-property, not just verdict.** On each of the three, `esbmc --binary
--multi-property` now reports *exactly* CBMC's failing set, and the substantive alignment
assertion passes in both:

| Harness | ESBMC now | CBMC 6.10.0 |
|---|---|---|
| `non_null_check_cast` | 1 failed — `core_0` marker | `1 of 85 failed` — same marker |
| `non_null_check_as_ref` | 4 failed — `core_0..3` markers | `4 of 123 failed` — same markers |
| `non_null_check_as_mut` | 4 failed — `core_0..3` markers | `4 of 123 failed` — same markers |

⚠️ **Ground-truth correction — the recorded CBMC figure does not reproduce.** This section
previously recorded CBMC *proving* these three `SUCCESSFUL` at `0 of 2826 failed`. Re-run
today with the documented command (`cbmc <file>.out --function <symbol>`, CBMC 6.10.0), CBMC
reports **`VERIFICATION FAILED`** on all three, with the property counts in the table above —
all failures being Kani `reachability_check` markers. Neither the verdict nor the 2826 count
reproduces, and the discrepancy is unexplained (a different flag set or a transcription slip
in the original sweep are both plausible). **The sweep's "Matches CBMC — No: 3" row therefore
rests on an unreproducible CBMC baseline and must be re-measured on the next sweep** — if
CBMC does report FAILED, both tools agreed on the verdict all along and the corpus had *zero*
verdict mismatches. What is certain either way: ESBMC failed an alignment check that CBMC
passes, and no longer does.

❌ **Alignment does *not* explain the 41-crash `align_offset`/`align_to` cluster** — the
earlier claim that it did, and that alignment modelling was therefore "the single
highest-leverage gap in the corpus", is **disproven**. On the fix branch
`check_align_offset_u32` still aborts with `ERROR: Can't construct rvalue reference to array
type during dereference` (`dereference.cpp:988`). That cluster is an independent ESBMC
dereference limitation and is now the largest single item in the corpus; see UMBRELLA #3.

**✅ Fixed 2026-07-18 (reproduced with plain C, no Kani corpus needed).**
`int x; assert((unsigned long)&x % 4 == 0)` compiled with `goto-cc` reproduced the mismatch at
minimal size — CBMC SUCCESSFUL, ESBMC FAILED. Diagnosis: ESBMC's SMT layer (`smt_memspace.cpp`)
already asserts `base % alignment == 0` **when the object type carries an `"alignment"`
attribute**, and the C-frontend padding pass sets it on aggregates — but a plain scalar
(`int x;`) has none, so its base was unconstrained and `&x % 4` was satisfiable-false.
(Native ESBMC via `__ESBMC_assert` reports the same FAILED, so this was never
`--binary`-specific; `malloc`'d objects already verified aligned because the allocation path
supplies alignment — only DECL'd scalars/objects were missing it.) Fixed in the CBMC reader
(`read_cbmc_goto_object.cpp::set_object_alignment`): every loaded object symbol whose type
lacks an `"alignment"` gets `config.ansi_c.max_alignment()` — `≥` the natural alignment of
every scalar, a power of two (so trivially placeable, no UNSAT), and matching CBMC's own
over-aligned object bases (empirically CBMC aligns every object to `≥32`). Scoped to the CBMC
reader, so native frontends are untouched. Verdict parity with CBMC, dual-solver, across
`int`/`long` stack vars, array elements, struct fields, globals, and pointer-cast checks
(`cbmc_alignment` SUCCESSFUL / `cbmc_alignment_fail` — `&x % 4 == 1` — FAILED); the full
`goto-transcoder` suite and reader unit tests still pass. This closes the 3 corpus mismatches
(`check_cast`/`check_as_ref`/`check_as_mut`); the 41-crash `align_offset`/`align_to` cluster is
the *separate* `rvalue reference to array` dereference limitation, not this. Precision (never
soundness) — ESBMC only ever over-reported.

**Axis 3 (solver performance)** is now the largest non-crash bucket: 140 ESBMC timeouts at a
40 s cap versus CBMC's 35, concentrated in `slice` (84 N/A).

**Reproduce:** for each harness, the symbol is `_` + the text after `__` in the `.out`
filename; run `esbmc --binary <file>.out --function <symbol>` against
`cbmc <file>.out --function <symbol>` and compare verdicts (without `--function`, ESBMC
wraps the boilerplate main and reports a vacuous SUCCESSFUL). A `Yes` means *ESBMC agrees
with CBMC*, not *the harness proved clean* — most FAILEDs on both sides are Kani
`reachability_check` coverage markers (see UMBRELLA #1/#2).

---

## Global corpus sweep — 2026-08-26 (re-measured on a regenerated corpus)

A re-run of the 2026-07-16 sweep against **ESBMC `master`** (`b432979746`) with the corpus
**regenerated from scratch** rather than reused: `verify-rust-std` @ `43bd3b1` (2026-08-25,
"Challenge 12: NonZero"), Kani 0.67.0 built from the pinned `tool_config/kani-version.toml`
commit `d4df833c`, corpus produced by `kani verify-std --only-codegen --keep-temps`. That
yields **1,747** `.out` goto-binaries (`core` 1,745, `alloc` 2) — **372 more than July's
1,375**, nearly all in `num`, from the NonZero challenge. Counts are therefore not directly
comparable to July's per-module table; rates are.

⚠️ **The oracle version differs from July's.** The pinned Kani requires **CBMC 6.8.0**, so
that is what this sweep used; July used 6.10.0. Any verdict difference from July must be
checked against that bump before being attributed to ESBMC.

Method unchanged: `esbmc --binary <file> --function <symbol>` (40 s cap) against
`cbmc <file> --function <symbol> --object-bits 12` (30 s cap). Wall clock **22 min** at
16-way parallelism. Every harness flagged as a crash or a mismatch was **re-run serially**;
all 79 reproduce, so none of the figures below is a parallelism artefact.

| | 2026-08-26 | 2026-07-16 |
|---|---|---|
| **Parses (GOTO built)** | **1747 / 1747 (100 %)** | 1375 / 1375 (100 %) |
| Matches CBMC — **Yes** | **1440** — 99.79 % of the 1443 both decided | 1110 — 99.7 % of 1113 |
| Matches CBMC — **No** | **3** | 3 |
| Matches CBMC — **Crashes** | **76** (56 × rc=134, 20 × rc=139) | 76 (53 × rc=134, 23 × rc=139) |
| N/A (either side timed out/errored) | 228 | 186 |
| **Unsound misses** | **0** | 0 |

Every one of ESBMC's **211 `VERIFICATION SUCCESSFUL`** verdicts is corroborated by CBMC on
the same binary — agreement splits 211 SUCCESS/SUCCESS + 1229 FAILED/FAILED — so there is
still **not a single unsound miss** in the corpus. On 17 harnesses ESBMC returns a verdict
where **CBMC cannot**, aborting with `array too large for flattening`.

### The 2026-07-16 "unreproducible CBMC baseline" is resolved: two harness sets were conflated

The July section flags an unexplained discrepancy — it recorded CBMC *proving*
`check_cast` / `check_as_ref` / `check_as_mut` SUCCESSFUL at `0 of 2826 failed`, but a later
re-run found CBMC reporting `VERIFICATION FAILED` at `1 of 85` / `4 of 123`. **Both records
are correct; they are different harnesses with near-identical names.**

| Harness | CBMC 6.8.0 today | Matches which July record |
|---|---|---|
| `ptr::non_null::verify::non_null_check_cast` | `1 of 86 failed` — FAILED | the re-run's "1 of 85 failed" |
| `ptr::non_null::verify::non_null_check_as_ref` | `4 of 124 failed` — FAILED | the re-run's "4 of 123 failed" |
| `ptr::unique::verify::check_cast` | **`0 of 2609 failed` — SUCCESSFUL** | the original "0 of 2826 failed" |
| `ptr::unique::verify::check_as_ref` | **`0 of 2618 failed` — SUCCESSFUL** | " |

`ptr::unique::verify` defines its harnesses as the bare names `check_cast` / `check_as_ref` /
`check_as_mut`, while `ptr::non_null::verify` prefixes its own with `non_null_`. The bare
names in the original sweep resolved to the **`unique`** harnesses; the re-run resolved them
to the **`non_null`** ones. (`ptr::unique::verify` already carried these three bare-named
harnesses well before the July sweep — they are present at `28ab0a2a`, 2025-10-09.)

**Consequence: the corpus's 3 verdict mismatches were never closed.** They are
`ptr::unique::verify::{check_cast, check_as_ref, check_as_mut}`, they still mismatch on
`master` today, and **their root cause is not alignment** — so PR #6138 did not resolve them,
contrary to what §4.3/UMBRELLA #3 and the July section state. What PR #6138 did fix is real
and independently regression-tested; it simply was not these. The `non_null_check_*` trio
that the July re-run measured agrees with CBMC today.

**The residual `unique` false alarm.** All three are the same shape — read a value back out
through a `Unique` and compare it to the original:

```rust
let mut x: i32 = kani::any();
let unique = Unique::new_unchecked(&mut x as *mut i32);
assert_eq!(*unique.cast::<u32>().as_ref(), x as u32);   // check_cast
```

ESBMC reports the `assert_eq!` violated (`panicking::assert_failed_inner.assertion.4`); CBMC
proves it. **ESBMC is definitively the one at fault, and its own counterexample proves it** —
the trace is internally inconsistent. For `check_as_ref` with `x = -2`, `assert_eq!` lowers to
`*left_val == *right_val` where `left_val` is `&*unique.as_ref()` and `right_val` is `&x`;
**both point at the same object `x`**, yet the trace reads different values from them in the
same state:

```
State  4  unique.rs:278   x        = -2            <- kani::any::<i32>
State  6  unique.rs:281   unique   = { .={ .=&x }, .={} }
State  8  non_null.rs:431 var_0    = byte_extract_little_endian({ .=&x }, 0)   <- as_ptr
State 18  macros/mod.rs:44 var_5   = { .=var_6?1!0&0#2, .=&…::x?1!0 }          <- (left_val, right_val)
State 23  macros/mod.rs:46 var_12  = -1            <- *left_val   ✗ should be -2
State 25  macros/mod.rs:46 var_13  = -2            <- *right_val  ✓
State 26  macros/mod.rs:46 var_11  =  0            <- compare fails, panic reached
```

Two reads of the same location in one state cannot legitimately yield `-1` and `-2`, so the
counterexample is **spurious**: no such execution exists. The dereference of the pointer
*recovered from the aggregate* (`byte_extract_little_endian({ .=&x }, 0)` in `NonNull::as_ptr`)
loses its link to `x` and yields an unconstrained value, while the direct read of `x` keeps
it. That points at the `byte_extract` → dereference path rather than at arithmetic or
alignment — note `f2df960d08` ([pointer-analysis] *Resolve pointers an aggregate holds at an
offset*, #6981) is already on `master` and does **not** cover this shape.

**Solver-independent** — `--z3` and `--bitwuzla` both report `1 of 16 properties failed`, so
the defect is in the encoding/symex layer, not in a solver. Precision-losing, never unsound:
ESBMC only over-reports.

### The same family reproduces on ordinary C: a pointer read back through a union arm

Read as "a pointer held in an aggregate loses its object when it is recovered by a
byte-identical reinterpretation", the defect is testable without a Kani binary. Three plain-C
shapes of that reading are false alarms on `master` (`d1abfc8201`), under both solvers, over
`union { struct S { int *p; } s; int *q; }`:

| Written | Read | Verdict before |
|---|---|---|
| `u.s.p = &x` | `*u.q` | FAILED |
| `u.q = &x` | `*u.s.p` | FAILED |
| `u.a.p = &x` (two struct arms) | `*u.b.q` | FAILED |

A union's arms overlay, so every one of these reads back the pointer that was written. The
value set keys it under the path the write spelled, the read asks under its own, finds nothing,
and hands the dereference an unconstrained value — the corpus trace's end state exactly.
Closed by asking again under the paths that alias the one the read spells, with
`regression/esbmc/union_pun_pointer{,_fail}` pinning it.

**This is not the corpus harnesses.** Those recover the pointer through
`byte_extract_little_endian({ .=&x }, 0)`, which `get_value_set_rec` follows into the constant
struct under the read's own suffix rather than the one the byte offset names. CBMC binaries are
the only local producer of that shape — `goto-cc` does not persist `byte_extract` — so it stays
unmeasured here. ESBMC's own C path has a second, adjacent producer that is also still open:
`int *q; memcpy(&q, &s, sizeof q)` over a struct holding `&x` yields `q = INVALID`, that one
through the byte-loop write rather than the read.

### The three crash root causes are unchanged, in identity and in count

| Root cause | 2026-08-26 | 2026-07-16 | Where (now) |
|---|---|---|---|
| `ERROR: Can't construct rvalue reference to array type during dereference` (rc=134) | **44** | 41 | `slice` 32, `ptr` 7, `num` 5 |
| silent segfault, no diagnostic (rc=139) | **20** | 23 | `num` 12, `layout` 5, `char` 2, `collections` 1 |
| `ERROR: Bitwuzla error encountered` (rc=134) | **12** | 12 | `ptr` 12 |

Not one of the three has been fixed. This is consistent with the commit history: the 49
commits touching `cbmc_adapter.cpp` / `read_cbmc_goto_object.cpp` since 2026-07-01 are
breadth work — `__CPROVER_array_set`/`array_equal`/`havoc_object`, computed goto, `_Complex`,
JBMC ingestion — and none targets `dereference.cpp:988` or the Bitwuzla path. The
`rvalue reference to array` cluster remains **the largest single item in the corpus**, still
led by the `align_offset` / `align_to` / `align_to_mut` family, exactly as UMBRELLA #3 records.

**Per module** (Yes / No / Crashes / N/A), 2026-08-26:

| Module | Yes | No | Crashes | N/A | Total | July |
|---|---|---|---|---|---|---|
| `num` | 517 | 0 | 17 | 70 | 604 | 189/0/14/29 |
| `ptr` | 323 | 3 | 19 | 30 | 375 | 323/3/19/31 |
| `intrinsics` | 289 | 0 | 0 | 24 | 313 | 291/0/0/22 |
| `slice` | 86 | 0 | 32 | 83 | 201 | 85/0/32/84 |
| `convert` | 190 | 0 | 0 | 0 | 190 | 190/0/0/0 |
| `time` | 20 | 0 | 0 | 4 | 24 | 20/0/0/4 |
| `layout` | 9 | 0 | 5 | 0 | 14 | (in "other") |
| others (`ffi`, `str`, `ops`, `mem`, `char`, `vec`, `option`, `collections`, `array`) | 6 | 0 | 3 | 17 | 26 | 6/0/11/12 |

`ptr`, `slice`, `convert` and `time` are **numerically identical to July** on every column
but a timeout or two — the modules did not change, and neither did ESBMC's behaviour on them.
`num` more than tripled in size and its crash count barely moved (14 → 17): 12 ×
`nonzero_check_cmp_for_*` (silent segfault), 3 × `nonzero_check_isqrt_*` and 2 shift
harnesses (`rvalue reference to array`). Never the multiply family.

**UMBRELLA #1 and #2 are confirmed clean at full-sweep scale.** All **313** `intrinsics`
harnesses — the transmute family — build a GOTO program and none crashes or mismatches
(289 agree, 24 time out). The multiply family is 17/18 agreeing with one timeout and no
crashes. Both umbrellas can be closed.

### Where the effort should go

**Axis 3 (solver performance) has grown into the largest bucket.** ESBMC timed out on 155
harnesses at a 40 s cap against CBMC's 67, still concentrated in `slice` (83 N/A). Combined
with the 76 crashes, **231 of 1,747 (13.2 %)** never reach a comparable verdict, versus
**3 (0.17 %)** that reach a wrong one. Verdict *correctness* is not the bottleneck; reaching
a verdict at all is.

Ranked by harnesses recovered per fix:
1. **`rvalue reference to array` in `dereference.cpp`** — 44 crashes, one dereference
   limitation, the whole `align_offset`/`align_to` family.
2. **Solver performance on `slice`** — 83 N/A in one module.
3. **The `nonzero_*` silent segfault** — 12 crashes with no diagnostic at all. **The silence
   is fixed:** the crash handler was opt-in behind `--segfault-handler`, so an unflagged run
   left rc=139 as its only trace. A concise SIGSEGV/SIGBUS report is now installed
   unconditionally on the worker thread, on an alternate signal stack so a stack-exhaustion
   fault — the shape ESBMC's recursive walks produce — can still run a handler at all
   (`util/base/signal_catcher.cpp::install_fatal_signal_reporter`). `--segfault-handler`
   keeps its meaning: the full backtrace and memory map. Re-running the 12 with the flag is
   the next step, and needs the corpus.
4. **`Bitwuzla error encountered`** — 12 crashes, all `non_null_check_write_unaligned_*`;
   worth checking against Z3 to establish whether it is solver-specific.
5. **The `ptr::unique` false alarm** — only 3 harnesses, but it is the corpus's *only*
   remaining correctness defect. Its union-punning sibling on ordinary C is closed (see above);
   the corpus shape, which comes back through a `byte_extract` over a constant struct, is not.

**Item 5's family reproduces on plain C, no Kani binary needed.** Both siblings lose a
pointer's identity when it travels through raw bytes:

- A pointer stored through one union arm was invisible to a read through another —
  `value_sett::get_value_set_rec` keyed the object under the path the *write* spelled and
  looked up the path the *read* spelled. PR #7369.
- `memcpy` between a pointer object and a one-pointer struct fell back to `__memcpy_impl`'s
  byte loop, which drops the pointer to an INVALID value. The structural graft that should
  have caught it matched sub-objects by *depth* rather than by *type*: `extract_subobject`
  stopped at the shallowest byte-range match (the whole struct) and `replace_subobject` then
  rejected it against the destination's pointer leaf. Fixed in `memory_ops.cpp`;
  `regression/esbmc/memcpy_pointer_subobject{,_fail}`.

The corpus's own shape — `byte_extract_little_endian({ .=&x }, 0)` in `NonNull::as_ptr` — has
no local producer: `migrate.cpp:1647` is the only path that builds it and `goto-cc` does not
persist `byte_extract`. Building the Kani corpus locally therefore remains the enabler for
items 2-4 as well as for the last leg of item 5.

**Reproduce:** as before, the symbol is `_` + the text after `__` in the `.out` filename;
`esbmc --binary <file>.out --function <symbol>` against
`cbmc <file>.out --function <symbol> --object-bits 12`. Beware the bare-name collision
documented above: always match the *full* mangled symbol, never the trailing `check_*` text.

---

## UMBRELLA #1: Transmute/Type Reinterpretation Crashes

**Status**: 🟢 CRASH CHAIN RESOLVED + CBMC-verdict parity on the minimal reproducer (`check_typed_swap_u8`); other candidates pending
**Impact**: ~200+ tests
**Severity**: 🔴 CRITICAL
**Exit Codes**: rc=139 (both parse & verify) — **no longer reproduces** on `check_typed_swap_u8`

**Description**:
ESBMC crashes with segmentation fault when processing `transmute` operations and type-casting intrinsics. Both safe `transmute` and unsafe `transmute_unchecked` variants fail during both parse and verify phases. The lowering layer cannot properly represent bit-level type reinterpretation in the C intermediate representation.

**Root cause & fix (minimal reproducer `check_typed_swap_u8`) — ✅ crash chain resolved.**
The single rc=139 was not one bug but a chain of four, each masking the next; fixing all
four takes the reproducer from an immediate stack-overflow segfault to a clean end-to-end
verification verdict. Discovered and fixed by direct testing against the real Kani
CBMC binary (`--binary --function …check_typed_swap_u8`), dual-solver (Bitwuzla + Z3):

1. **Recursive-aggregate stack overflow → segfault** (`cbmc_adapter.cpp::fix_type`). Rust
   `core` aggregates are pervasively self-referential (a struct holding a pointer back to
   its own tag). `fix_type` inlined a tag's definition out of the struct-tag cache
   unconditionally, so a self-reference recursed forever and blew the stack — the literal
   rc=139. Fixed by threading an `expanding` set of the tag identifiers currently on the
   recursion stack; a tag already being inlined is left as a `symbol` type instead, which
   `migrate_type` resolves lazily via the symbol table — the same way ESBMC's own frontends
   encode recursive aggregates. A fresh stack is seeded per top-level type.
2. **`union` missing from the operand-wrap set → empty `constant_union2t` abort**
   (`cbmc_adapter.cpp::fix_expression`, §4.4 shape). Exactly the `pointer_offset`/`popcount`
   failure mode: a `union` constant carries its single initialiser as a raw operand, but
   `union` was absent from `fix_expression`'s wrap-set, so the operand never moved into the
   `"operands"` named-sub `migrate_expr`'s `forall_operands` reads. Migrate then built a
   `constant_union2t` with **no** `datatype_members`, which every consumer that indexes
   `datatype_members[0]` (value_set, dereference, symex_assign) aborts on. Rust's
   `MaybeUninit` makes this ubiquitous — its active variant's value is a nondet sideeffect
   that must survive migration, so the union stays soundly nondeterministic. Fixed by adding
   `"union"` to the wrap-set (symmetric to the pre-existing `"struct"`).
3. **Zero-sized union member → 65-bit-vs-64-bit sort mismatch** (`smt_solver.cpp`, union
   `with` encoding). A Rust enum payload union `{ Ok:(i64)=64b, Err:(())=0b }` written at
   its zero-sized `Err(())` variant took `mem_bits = 0`, and the encoding built a degenerate
   `get_uint_type(0)` bitvector; the solver widened the 0-width operand to 1 bit, so the
   `concat` produced a value **one bit wider** than the union sort (Z3/Bitwuzla both reject
   it). Fixed by recognising that a zero-sized member occupies no storage — writing it leaves
   the union's bit representation unchanged — and short-circuiting to the source value.
4. **Wide `byte_extract` → pointer/non-bv target yielded an 8-bit bitvector**
   (`smt_byteops.cpp::convert_byte_extract_bv_mode`). This is the **bit-level type
   reinterpretation** at the heart of the umbrella. ESBMC's own `byte_extract2t` is a
   byte-granular primitive — every internal construction uses an 8-bit type and the SMT
   conversion always extracted exactly one byte, ignoring the result type — but
   `migrate.cpp` maps CBMC's `byte_extract_little_endian` 1:1 with its (possibly wide)
   result type. Rust's `without_provenance_mut::<()>(0)` reinterprets integer `0` as a
   `*mut ()`, i.e. `byte_extract(0_u64, offset 0, *mut ())`, which produced an 8-bit
   bitvector assigned to a pointer-struct LHS. Fixed by generalising the extraction to
   `data.type`'s width and reinterpreting the extracted bits into the target sort via a
   `bitcast` when the target isn't a plain bitvector (pointer/float/aggregate; the
   int→pointer bitcast falls through to ESBMC's pointer typecast, giving a null pointer for
   `0`). The 8-bit path is byte-identical (`out_width == 8` collapses to the original
   single-byte extraction), so native frontends are unaffected.

**Verified — CBMC-verdict parity (roadmap §6 oracle).** On the same binary and function,
**CBMC 6.10.0 also reports `VERIFICATION FAILED`** (11 of 3036 checks), so ESBMC matches
CBMC's top-level verdict. Moreover the failures agree at the *property* level: all 11 of
CBMC's failures are Kani `reachability_check` coverage markers (`KANI_CHECK_ID_…`, which are
designed to "fail" when the code is reachable — not real assertion violations; the harness's
substantive checks all pass in both tools), and ESBMC's first-found failure —
`num::<impl usize>::abs_diff`, `KANI_CHECK_ID_core…::core_11`, line 1278 — is an **exact
match** to one of CBMC's 11 (ESBMC stops at the first failing property by default, CBMC
enumerates all). Separately: all 421 ESBMC unit tests pass; end-to-end C sanity across the
four reinterpret shapes (8-bit memcpy, union type-pun, float bit-reinterpret, int→pointer)
verifies SUCCESSFUL on both solvers, with a negative variant (wrong float bit-pattern)
correctly FAILED to prove the values are genuinely constrained.

**Full sweep — 131/133 crash-free (2026-07-14).** The entire flat `core::intrinsics::verify`
transmute module — **133 harnesses** (28 `transmute_2ways`, 56 `transmute_unchecked`, the
`typed_swap`/`transmute_zero_size` cases, and the full `should_succeed`/`should_fail`
conversion matrix) — was run against the four fixes. **131 (98.5 %) are crash-free**, each
reaching a `VERIFICATION FAILED` verdict with no segfault, abort, `migrate expr failed`,
unresolved-tag, or SMT sort error (the baseline was "all rc=139"). The **2** exceptions are
solver *timeouts* at `--timeout 90` — `check_transmute_slice_metadata` and
`check_transmute_unchecked_slice_metadata` (fat-pointer / slice-metadata transmutes) — both
of which lower to a GOTO program cleanly (~10 s), i.e. a solver-performance limit, not a
crash. CBMC 6.10.0 verdict parity spot-checked on three (`check_typed_swap_u8`,
`transmute_2ways_f32_to_i32`, `should_succeed_tuple_to_array`): all three `VERIFICATION
FAILED` in **both** tools with failures *exclusively* Kani `reachability_check` markers
(3/7120 and 5/382 — not real assertion violations), so ESBMC's matching FAILED is correct
parity, including on the `should_succeed` harness which raw-FAILs at the CBMC level too. See
the 2026-07-14 reassessment near the top of this section for the cross-umbrella picture.

**Still open (this umbrella):** (a) ESBMC stops at the first failing property — a
`--multi-property` run to confirm it reproduces *all* of CBMC's reachability markers (not
just the first) would tighten parity from verdict-level to full property-set; (b) full CBMC
per-property parity is spot-checked (3/133), not exhaustive — a batch CBMC cross-run would
confirm the remaining 128; (c) the 2 slice-metadata timeouts want a solver-performance look
(fat-pointer reinterpret encoding).

**(d) CBMC-binary regression fixtures — ✅ closed, to the extent goto-cc can express the
four shapes.** Attempting the fixtures surfaced (and fixed) a live crash: the
recursive-aggregate shape #6049's load-time guard covered crashed again at *symex* time on a
plain linked list — now fixed with consistent recursive-type spellings (§4.3) and pinned by
`cbmc_recursive_struct{,_fail}` (self- and mutual recursion). The union-operand shape is
pinned by `cbmc_union_constant{,_fail}` (designated-initializer constant — the exact
`constant_union2t`-with-no-members abort path — plus a global union initializer, member
write/read, and union copy; verdict parity dual-solver). The remaining two shapes are **not
goto-cc-expressible** and stay covered only by the live Kani-binary validation: the
zero-sized-union-member sort mismatch needs a 0-width member, and CBMC 6.8.0 itself fails on
the GCC empty-struct encoding (`l2_rename_rvalues case 'struct' not handled` — no parity
target exists); the wide `byte_extract` reinterpret is introduced by CBMC's own symex, never
persisted into a `.goto` by goto-cc (same finding as the byte-op wrap-set audit) — a
committed Kani binary corpus is the way to pin those two, tracked under axis 1/2 above.

**Affected Operations**:
- `mem::transmute()` - type reinterpretation
- `mem::transmute_unchecked()` - unchecked variant
- Type casts across different layouts
- Pointer/reference address preservation

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify19check_typed_swap_u8
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify24transmute_2ways_i8_to_u8
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify26transmute_2ways_f32_to_i32
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify34transmute_unchecked_2ways_i8_to_u8
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify27check_transmute_ptr_address
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify10struct_mod28transmute_2ways_arr_to_tuple
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify29should_succeed_tuple_to_array
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core10intrinsics6verify19check_typed_swap_u8
```
(Simplest failing case - basic u8 swap operation)

---

## UMBRELLA #2: Arithmetic Verification Failures

**Status**: 🟢 CRASH CHAIN RESOLVED + CBMC-verdict parity across the multiply family (54 harnesses swept, 53 cross-checked against CBMC); property-set parity confirmed on the reproducer
**Impact**: ~150+ tests
**Severity**: 🔴 CRITICAL
**Exit Codes**: rc=139 (both parse & verify) — **no longer reproduces** on any of the 54 multiply harnesses

**Description**:
ESBMC crashes during symbolic execution of checked/unchecked arithmetic operations, particularly multiply operations with edge cases. Tests for widening multiplication, carrying multiplication, and edge case validation all fail during the verification phase.

**Root cause & fix — ✅ no arithmetic-specific fix required; the umbrella #1 crash chain
was the shared root cause.** The rc=139 that defined this umbrella was the same recursive-
aggregate / operand-wrap chain fixed for UMBRELLA #1 (`fix/cbmc-adapter-recursive-type-overflow`),
not a distinct arithmetic-encoding bug. With those fixes in place, ESBMC's existing
`overflow_result-*` / `overflow-*` handling (already in `fix_expression`'s operand-wrap set,
§4.4) and its native wide-multiply / 128-bit / `ieee_*` encodings verify the whole multiply
family correctly. Confirmed by direct testing against the real Kani CBMC binaries and CBMC
6.10.0 as the §6 oracle.

**Full sweep — 54/54 crash-free, 53 cross-checked to CBMC-verdict parity (2026-07-16).** Every
`core::num::verify` multiply harness in the `verify-rust-std` / Kani corpus — the complete
`widening_mul`, `carrying_mul`, `unchecked_mul`, and `checked_unchecked_mul` set across
`u/i{8,16,32,64,128}` plus `usize`/`isize`, 54 harnesses — was run under
`esbmc --binary --function <harness>` and cross-checked against `cbmc --function <harness>`
on the identical binary:
- **0 crashes / aborts / migrate errors / SMT-sort errors** across all 54 (baseline was
  rc=139 on all).
- **Top-level verdict parity on all 53 harnesses CBMC could decide**: every ESBMC verdict
  equals CBMC's. The 12 SUCCESSFUL cases (`_small`/`checked_unchecked_*`) are SUCCESSFUL in
  CBMC too (`fails=0`), so no unsound miss; the 41 cross-checked FAILED cases FAIL in CBMC
  too. The 54th, `carrying_mul_u16_full_range`, is solver-bound in CBMC (fully-symbolic full
  16-bit range) and did not terminate; ESBMC returns FAILED in ~7 s, consistent with the
  family — a CBMC solver-performance limit, not a divergence.
- **Every CBMC failure is a Kani `reachability_check` coverage marker** (`KANI_CHECK_ID_…`,
  `real_fails=0` in all 53) — the same "designed to fail when reachable, not a real
  assertion violation" pattern as UMBRELLA #1. The substantive arithmetic checks (CBMC's
  `attempt to multiply with overflow` etc.) all **SUCCEED** in both tools. The
  `_small`→SUCCESSFUL / `_large`/`_edge`→FAILED split is *real and matches CBMC* (the marker
  is path-infeasible in the bounded `_small` harnesses), not an ESBMC artefact.

**Property-set parity (tightens axis 2 for this family).** On the minimal reproducer
`widening_mul_u8`, `esbmc --binary --multi-property` reports **exactly** CBMC's 6 failing
markers — `core_158/159/160/161` (`carrying_mul_add`) and `core_170/171`
(`widening_mul_u8`) — with all 40 other properties passing, matching CBMC's per-property
results (6 of 2841 failed, all reachability markers). This is the full-set parity that
UMBRELLA #1's "still open (a)" asked for, delivered here for the arithmetic family.

**Regression fixtures added** (`regression/goto-transcoder/`, small hand-written C compiled
with `goto-cc` — the 3.2 MB Kani binaries are too large to vendor): `cbmc_mul_overflow`
(`__builtin_mul_overflow` → CBMC `overflow_result-*`, the exact node `carrying_mul_add`
emits), `cbmc_widening_mul` (u8×u8→u16 hi/lo split, the `widening_mul` semantics), and
`cbmc_int128_mul` (128-bit multiply), each with a `_fail` negative variant. All six verify to
the CBMC verdict on the `--binary` path.

**Affected Operations**:
- `u{8,16,32,64,128}::checked_mul()`
- `u{8,16,32,64,128}::unchecked_mul()`
- `i{8,16,32,64,128}::checked_mul()`
- `i{8,16,32,64,128}::unchecked_mul()`
- Widening multiply (`u8::widening_mul_u8()`)
- Carrying multiply (`u8::carrying_mul_u8()`)

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core3num6verify15widening_mul_u8
_RNvNtNtCsfemxtvIyyHd_4core3num6verify22carrying_mul_u32_small
_RNvNtNtCsfemxtvIyyHd_4core3num6verify22unchecked_mul_u32_edge
_RNvNtNtCsfemxtvIyyHd_4core3num6verify24checked_unchecked_mul_i8
_RNvNtNtCsfemxtvIyyHd_4core3num6verify27unchecked_mul_i128_large_neg
_RNvNtNtCsfemxtvIyyHd_4core3num6verify25widening_mul_u64_mid_edge
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core3num6verify15widening_mul_u8
```
(Basic u8 widening multiply - smallest failing case)

---

## UMBRELLA #3: Pointer Operations Crash

**Status**: 🟠 PARTIAL — parses 100 %, 323/326 decided harnesses match CBMC (2026-08-26); the 3 false alarms are ❌ **still open** (`ptr::unique`, not alignment — the PR #6138 attribution was a harness-name conflation, see the 2026-08-26 sweep), residual = **19 crashes**, led by the `rvalue reference to array` dereference limitation
**Impact**: ~60+ tests
**Severity**: 🔴 CRITICAL
**Exit Codes**: rc=139 → now **rc=134** for the `align_offset` family (clean abort, not a segfault); no parse-phase crash remains

**Description**:
ESBMC segfaults on pointer manipulation intrinsics (align_offset, read, offset_from, etc.). Crashes occur during C generation phase in the lowering layer, indicating fundamental issues in pointer semantics translation from Rust to C.

**Re-scoped by the 2026-07-16 global sweep.** The original description is superseded: there
is **no parse/lowering crash** — all 375 `ptr` harnesses build a GOTO program, and 323 match
CBMC. The reproducer `check_align_offset_u8` is crash-free (as the 2026-07-14 reassessment
recorded), but **that is the only width that works**: `check_align_offset_{u16,u32,u64,u128,
4096,5}` and the `align_to`/`align_to_mut` family abort with `ERROR: Can't construct rvalue
reference to array type during dereference` — an ESBMC **dereference** limitation, not
pointer-semantics translation. Umbrella #3 was therefore declared crash-free on the one
width that happens to pass. What remains is three concrete items:
1. **`rvalue reference to array` dereference — now the top item** (41 crashes corpus-wide:
   `slice` 32, `ptr` 7, `num` 2). `dereference.cpp:988` cannot build an rvalue reference to
   an array-typed object, which is what the whole `align_offset`/`align_to`/`align_to_mut`
   family needs. This is an ESBMC dereference limitation, unrelated to alignment modelling
   (see below) — and it is the largest single crash cluster left in the corpus.
2. **`Bitwuzla error encountered`** on `non_null_check_write_unaligned_*` (12, all `ptr`).
3. **Alignment modelling — ✅ done (2026-07-17, PR #6138), but it closed nothing in this
   corpus.** ESBMC left object base addresses unconstrained; it now constrains them to the
   type's alignment. This was **not** `--binary`-specific — scalars were unconstrained on
   every path, including the plain C frontend — and the fix is real and regression-tested.
   ❌ But it did **not** resolve the 3 corpus false alarms, contrary to this section's
   earlier claim. Those are `ptr::unique::verify::{check_cast, check_as_ref, check_as_mut}`;
   they still mismatch on `master` as of 2026-08-26, and the failing property is an
   `assert_eq!` reading a value back through `Unique`, not an alignment assertion. The
   earlier attribution came from resolving those bare harness names to the `non_null_check_*`
   harnesses — see the 2026-08-26 sweep. It also did not fix the `align_offset`/`align_to`
   cluster: item 1 above is what that family needs.
4. **The `ptr::unique` false alarm — open.** 3 harnesses, the corpus's only remaining
   correctness defect.

**Affected Operations**:
- `*const T::read()` / `*mut T::read()` - unsafe pointer dereference
- `*const T::align_offset()` / `*mut T::align_offset()` - alignment calculation
- `*const T::offset_from()` / `*mut T::offset_from()` - pointer distance
- Pointer alignment verification

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core3ptr6verify15check_read_u128
_RNvNtNtCsfemxtvIyyHd_4core3ptr6verify21check_align_offset_u8
_RNvNtNtCsfemxtvIyyHd_4core3ptr6verify23check_align_offset_4096
_RNvNtNtCsfemxtvIyyHd_4core3ptr6verify22check_align_offset_zst
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core3ptr6verify21check_align_offset_u8
```
(Basic u8 alignment offset - simplest pointer operation)

---

## UMBRELLA #4: Memory Swap Operations Unsupported

**Status**: 🔴 BROKEN
**Impact**: ~20+ tests
**Severity**: 🟠 HIGH
**Exit Codes**: rc=139 (both parse & verify)

**Description**:
`mem::swap` and collection swap operations (Vec, VecDeque) crash during both parsing and verification. These are fundamental memory safety operations that ESBMC cannot currently verify.

**Affected Operations**:
- `mem::swap::<T>()` - primitive type swap
- `Vec::swap()` - vector element swap
- `VecDeque::swap()` - double-ended queue swap
- `mem::swap()` with aggregate types

**Test Candidates** (pick one):
```
_RNvNtNtCsldpw2oyRQaa_5alloc3vec6verify18verify_swap_remove
_RNvNtNtNtCsldpw2oyRQaa_5alloc11collections9vec_deque6verify19check_vecdeque_swap
_RNvNtNtCsfemxtvIyyHd_4core3mem6verify20check_swap_primitive
_RNvNtNtCsfemxtvIyyHd_4core3mem6verify22check_swap_adt_no_drop
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core3mem6verify20check_swap_primitive
```
(Primitive type swap - simplest swap operation)

---

## UMBRELLA #5: Float-to-Integer Conversion Crashes

**Status**: 🔴 BROKEN
**Impact**: ~100+ tests
**Severity**: 🟠 HIGH
**Exit Codes**: rc=139 (both parse & verify)

**Description**:
Unchecked float-to-integer conversion operations fail across all precision levels (f16, f32, f64, f128) and all target integer types (i8 through i128, u8 through u128, isize, usize). Both checked and unchecked variants crash.

**Affected Operations**:
- `f16::to_int_unchecked()` / `to_int_checked()`
- `f32::to_int_unchecked()` / `to_int_checked()`
- `f64::to_int_unchecked()` / `to_int_checked()`
- `f128::to_int_unchecked()` / `to_int_checked()`
- All target types: i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core3num6verify31checked_f32_to_int_unchecked_i8
_RNvNtNtCsfemxtvIyyHd_4core3num6verify32checked_f32_to_int_unchecked_i32
_RNvNtNtCsfemxtvIyyHd_4core3num6verify32checked_f64_to_int_unchecked_i64
_RNvNtNtCsfemxtvIyyHd_4core3num6verify33checked_f16_to_int_unchecked_i128
_RNvNtNtCsfemxtvIyyHd_4core3num6verify34checked_f128_to_int_unchecked_usize
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core3num6verify31checked_f32_to_int_unchecked_i8
```
(f32 to i8 conversion - simplest float-to-int case)

**Narrowed 2026-08-30: the C-expressible subset is not the problem.** Float-to-integer
conversion through a `goto-cc` binary works and matches CBMC — `f32`/`f64`/`long double`/
`__float128` into `int8_t`/`int32_t`/`int64_t`/`uint32_t`, *including* out-of-range conversions
that are UB in C (`(int8_t)1.0e30f`). Pinned as
`cbmc_float_to_int{,_range,_wide}`. So whatever crashes here is in **what Kani emits and
`goto-cc` does not** — the obvious suspects being `f16` (no C spelling here) and Rust's
saturating-cast lowering, rather than float-to-int conversion as such. Do not go looking for
this one in C.

---

**Narrowed 2026-08-30: a C struct swap is fine.** Swapping two structs through three
`memcpy`s — the shape `mem::swap` lowers to — matches CBMC, members and bytes
(`cbmc_struct_swap`). As with #5, the failure is in Kani's own lowering rather than in the
underlying operation.

## UMBRELLA #6: Slice and Collection Operations Crash

**Status**: 🔴 BROKEN
**Impact**: ~15+ tests
**Severity**: 🟠 HIGH
**Exit Codes**: rc=139 (both parse & verify)

**Description**:
Slice operations (reverse) and Option/Vec conversions fail in the verifier. These are fundamental data structure operations that ESBMC cannot abstract properly.

**Affected Operations**:
- `[T]::reverse()` - slice reversal
- `Option<T>::as_slice()` - option to slice conversion
- Slice borrowing and manipulation

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core5slice6verify13check_reverse
_RNvNtNtCsfemxtvIyyHd_4core6option6verify15verify_as_slice
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core5slice6verify13check_reverse
```
(Basic slice reverse - simplest collection operation)

---

**Narrowed 2026-08-30: the C-expressible subset is not the problem.** In-place reversal of an
`int` array matches CBMC, and so does a hand-rolled `{ptr, len}` slice struct summed over both
the whole buffer and a borrowed sub-slice (`buf + 2`). The closest shape to what Kani generates
— reversal over a **symbolic** length, `__CPROVER_assume(n >= 1 && n <= 6)`, asserting the ends
swap — also agrees. Pinned as `cbmc_slice_{reverse,borrow,symbolic_len}`.

That covers slice reversal, slice borrowing and symbolic extents, i.e. the three things
"Affected Operations" names, so the residue is `Option<T>::as_slice()` and Rust's own slice
representation rather than the operations themselves — the same conclusion as #4 and #5.

## UMBRELLA #7: Contract System Causes Aborts (Parse Succeeds, Verify Fails)

**Status**: 🟠 PARTIAL
**Impact**: ~50+ tests
**Severity**: 🟠 HIGH
**Exit Codes**: rc=0 (parse), rc=134 (verify - SIGABRT)

**Description**:
Tests that successfully parse (rc=0) generate valid GOTO programs, but verification phase terminates with SIGABRT. Root cause appears to be:
1. Contract registration system losing metadata (200+ "dropping thread_local" warnings)
2. Closure handling in `kani_force_fn_once` / `kani_apply_closure`
3. Panic scenario verification assertions failing
4. Resource exhaustion or assertion violations in verification engine

This is distinct from umbrella issues #1-6 because parse phase succeeds.

**Affected Operations**:
- `Duration::checked_sub()` with contracts
- Panic scenario verification (`*_panics` variants)
- Any operation with higher-order contracts or closures

**Test Candidates** (pick one):
```
_RNvNtNtCsfemxtvIyyHd_4core4time15duration_verify20duration_checked_sub
_RNvNtNtCsfemxtvIyyHd_4core4time15duration_verify27duration_checked_sub_panics
```

**Minimal Reproducer**:
```
_RNvNtNtCsfemxtvIyyHd_4core4time15duration_verify20duration_checked_sub
```
(Duration checked subtraction - parse succeeds, verify aborts)

**Notable Warning Pattern**:
```
WARNING: CBMC adapter: dropping 'thread_local' on symbol _R...kani_register_contract...
WARNING: CBMC adapter: dropping 'thread_local' on symbol _R...kani_force_fn_once...
WARNING: CBMC adapter: dropping 'thread_local' on symbol _R...tmp_statement_expression
```
(Hundreds of these in verify.log for this category)

---

## UMBRELLA #8: Generic Type Instantiation Limits

**Status**: 🟠 PARTIAL
**Impact**: ~50+ tests
**Severity**: 🟡 MEDIUM
**Exit Codes**: rc=139 (both parse & verify)

**Description**:
Tests with deeply nested generic type parameters cause ESBMC to crash during lowering. The C type representation becomes too complex or hits internal limits. Symbol names suggest complex generic instantiation (e.g., `10struct_mod28transmute_2ways_arr_to_tuple` indicates struct-generic-array-transmute combinations).

**Affected Operations**:
- Transmute with generic aggregate types (structs, tuples, arrays)
- Generic closures with Option/Result wrappers
- Deeply nested type parameters in contracts

**Test Candidates** (pick one):
```
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify10struct_mod28transmute_2ways_arr_to_tuple
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify10struct_mod29transmute_2ways_struct_to_arr
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify10struct_mod31transmute_2ways_struct_to_tuple
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify6i8_mod28transmute_2ways_arr_to_tuple
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify7arr_mod28transmute_2ways_arr_to_tuple
```

**Minimal Reproducer**:
```
_RNvNtNtNtCsfemxtvIyyHd_4core10intrinsics6verify10struct_mod28transmute_2ways_arr_to_tuple
```
(Struct-generic transmute - represents generic type complexity)

---

## PRIORITY MATRIX FOR INVESTIGATION

> **Note (2026-07-14):** this matrix reflects the *pre-fix* baseline. The four UMBRELLA #1
> fixes made all eight umbrella minimal reproducers crash-free (§ Reassessment above), so
> the tiering below now ranks *residual* work — verdict parity, solver performance, and the
> non-crash gaps — rather than crash elimination. Re-tier after the global corpus sweep.

### Tier 1 - Highest ROI (affects most tests, likely shared root cause)

| Issue | Tests | Priority | Reason |
|-------|-------|----------|--------|
| **UMBRELLA #1**: Transmute | 200+ | 🔴 P0 | Fundamental unsafe feature, highest test count |
| **UMBRELLA #2**: Arithmetic | 150+ | 🔴 P0 | Common verification goal, large impact |

### Tier 2 - High Impact (medium test count, critical features)

| Issue | Tests | Priority | Reason |
|-------|-------|----------|--------|
| **UMBRELLA #5**: Float→Int | 100+ | 🟠 P1 | Numeric safety, medium test count |
| **UMBRELLA #3**: Pointers | 60+ | 🟠 P1 | Memory safety critical, 60+ tests |

### Tier 3 - Medium Priority (parse succeeds or scope-limited)

| Issue | Tests | Priority | Reason |
|-------|-------|----------|--------|
| **UMBRELLA #7**: Contracts | 50+ | 🟡 P2 | Parse succeeds (different pattern), new info |
| **UMBRELLA #8**: Generics | 50+ | 🟡 P2 | Scope limitation, architectural |

### Tier 4 - Lower Priority (smaller test sets)

| Issue | Tests | Priority | Reason |
|-------|-------|----------|--------|
| **UMBRELLA #4**: Swap | 20+ | 🟡 P3 | Specific operations, lower count |
| **UMBRELLA #6**: Collections | 15+ | 🟡 P3 | Data structures, smallest set |

---

## Recommended Investigation Order

1. **Start with UMBRELLA #1 (Transmute)**:
   - Simplest test: `check_typed_swap_u8`
   - Affects 200+ tests
   - Likely points to fundamental lowering issue

2. **Then UMBRELLA #2 (Arithmetic)**:
   - Simplest test: `widening_mul_u8`
   - Affects 150+ tests
   - May share root cause with #1

3. **Then UMBRELLA #7 (Contracts)**:
   - Different pattern (parse succeeds)
   - Will require different debugging approach
   - May reveal verification-layer issues

4. **Remaining issues** can be addressed after the above are stabilized

---

## Test Execution Notes

All tests are located under the Kani benchmarks output directory, referred to
below as `$KANI_BENCHMARKS_OUT` (e.g. `<kani-benchmarks-root>/out`):
`$KANI_BENCHMARKS_OUT/<test-name>/`

Each test directory contains:
- `parse.log` - output from C generation phase (Kani → ESBMC C)
- `verify.log` - output from symbolic verification phase (ESBMC SMT solving)

**To investigate a specific test**:
```bash
cd "$KANI_BENCHMARKS_OUT/<test-name>"
tail -100 parse.log   # Check for parse phase errors
tail -100 verify.log  # Check for verification phase errors
```

---

## Additional Metadata

**Test Suite Coverage**:
- ✅ core::convert - PARTIAL (type conversions)
- 🔴 core::intrinsics - BROKEN (unsafe ops)
- 🔴 core::mem - BROKEN (memory operations)
- 🔴 core::num - BROKEN (arithmetic)
- 🔴 core::option - BROKEN (option types)
- 🔴 core::ptr - BROKEN (pointer manipulation)
- 🔴 core::slice - BROKEN (slice operations)
- 🟠 core::time - PARTIAL (contracts abort)

**Exit Code Reference**:
- `0` = Success
- `134` = SIGABRT (abort signal - assertion/contract failure)
- `139` = SIGSEGV (segmentation fault - memory access violation)

**Warning Pattern Index**:
- Thread-local loss: "`CBMC adapter: dropping 'thread_local'`" (200+ per test)
- Found in: Umbrella #7 tests (contracts), partially in #8 (generics)
