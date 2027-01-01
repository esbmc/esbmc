# Finish moving the pointer analysis to IREP2

**Status at 2027-01-01:** steps 1-3 and 5 done; step 7 done
except `#exact_alignment`, the open item of step 4, which goes with the rest of
step 6: `object_base_alignment`, the solver and the simplifier. That PR is
next. Parent record: [`irep2-migration.md`](irep2-migration.md).

**Finding.** `src/pointer-analysis` already runs on `expr2tc`/`type2tc`: value sets, Andersen and nearly all of `dereference.cpp`. What is left is about 20 legacy sites (master `d890449fcf`), so this is a cleanup with one hard part: alignment.

**Goal.** No `exprt`, `typet`, `irept`, `get_type()` or `migrate_*` in the directory, with the same GOTO programs, verdicts and goto-binary format.

## Steps, one PR each
1. **Remove dead code.** `has_failed_symbol` has two overrides and no caller, and nothing sets `#failed_symbol`. Drop both overrides, the virtual, the `irept` accessors and unused legacy includes. The constant `a_failed_symbol` stays: removing it renumbers the interned strings, which reorders hash-ordered output, e.g. the loop-invariant havocs.
2. **Build failed symbols natively.** `make_failed_symbol` (`dereference.cpp:934`) went through `symbol_expr` + `migrate_expr` and swapped `migrate_namespace_lookup`. It now calls `symbol_expr2tc`, which gives the same type, name and level.
3. **Port `value_set_analysist`.** `get_entries_rec` and `check_type` take `type2tc`, reading `get_type2()`, and the leak check (`symex_main.cpp`) passes its `type2tc` without migrating back. `migrate_type` maps `c_enum`, which only the CBMC reader produces, to an integer of `int` width, so on 32-bit targets such a global now counts as able to hold an address, as an enum from Clang does.
4. **Carry alignment in IREP2.** Add the missing attributes as unreflected fields, like `struct_type2t::alignment`, and fill them in `migrate.cpp` both ways.
   - *Done:* `union_type2t::alignment`, so `new` of an over-aligned union returns an address of its alignment. Before C++17 `new` ignores an extended alignment, which `cpp_memory.cpp` now models for structs too.
   - *Done:* a union's `packed`, a field that existed but was never filled. It is reflected, as for structs, so a packed union no longer equals an unpacked one. `alignment()` now returns an explicit alignment of a packed type unchanged: it took the smaller of that and the natural one, which put a `packed, aligned(16)` member at the wrong offset and `malloc` storage below `max_align_t`. Such a union is also padded to its alignment. `new` of a packed type gets the alignment of its size.
   - *Open:* `#exact_alignment`. The Rust frontend sets it on every object, scalars included, whose types have no room for it, so it describes the object and fits step 7's accessors better. A field filled by `migrate_type` also interns the key early, which renumbers later strings and reorders hash-ordered output (the value sets `regression/csmith/csmith07` prints).
   - *Done:* `max_field_alignment` (`#pragma pack(n)`), for structs and unions. A temporary built from an IREP2 type is now only n-aligned, like a declared object of the type, so a misaligned access to it is reported. `new` and the storage of a thrown object stay aligned for any object of their size.
5. **Add `type2tc` overloads** of `alignment()` and `object_base_alignment()` in `type_byte_size.cpp`. Assert in a debug build that they agree with the legacy ones across the regression suite.
   - *Done:* the legacy `object_base_alignment()` makes the assertion, so it covers every object step 6 switches. It skips the types whose alignment `migrate_type` loses. Step 6 has to settle these three first:
     - A `_BitInt` wider than 64 bits is a plain integer in IREP2, so the overload answers its size: 16 for an object of `_BitInt(65)`, where the legacy one answers 8. That would hide misaligned accesses.
     - A vector's alignment is set on its type and dropped, so a 32-byte vector goes from 32 to the 16 its size admits.
     - An unnamed bit-field does not raise its record's alignment on x86. The overload knows it by its name; `migrate_type_back` does not, so a `new` object of `struct { int : 20; }`, 3 bytes, goes from 4 to 2.
6. **Switch the alignment sites** of `dereference.cpp`, in several parts.
   - *Done:* the sites that have only an IREP2 type: `is_aligned_member`, `spanning_step`, `add_stitched_struct_candidate` and the fallback of `record_alignment`. They no longer count an unnamed bit-field on x86, which `migrate_type_back` made them do: reading a `struct { char a; int : 20; }` at an odd offset of a `short` array was reported as misaligned.
   - *Done:* `record_alignment`, which reads the tag symbol's `get_type2()`. `add_padding` records the alignment of a Clang record, `_BitInt` and vector members included, so both forms agree.
   - *Open, next:* `dereferencet::object_base_alignment`, the solver (`init_pointer_obj`) and the simplifier (`base_is_aligned`), in the same PR, since all three must get the same number. They read attributes of the object, `_Alignas` on a scalar or an array and `#exact_alignment`, which no IREP2 type holds.
7. **Move object attributes off the type.** `alignment` (`value_set.cpp:1631`), `#constant` (`dereference.h:876`) and `#immutable_binding` (`dereference.cpp:4050`) describe the object, so expose them through `symbolt` accessors.
   - *Done:* `symbolt::explicit_alignment()`, `is_const_qualified()` and `is_immutable_binding()`, which still read the legacy type. They replace every such read here but the one in `dereferencet::object_base_alignment`.
   - *Open:* an accessor for `#exact_alignment`, in the PR that finishes step 6, its first user.
8. **Lock it in.** Add a CI grep that fails on new legacy uses here; update the module README and `irep2-migration.md`.

## Risks
- **Missed or false alignment bugs** (steps 4-7): a lost `packed` or `pack(n)` changes verdicts without a crash.
- **New aborts** (step 3): `get_type2()` migrates symbols that nothing reads in IREP2 today, and incomplete types may assert.
- **Type identity** (step 4): new fields must stay out of equality and hashing, or equal types stop matching.

## Checks for every PR
- `scripts/irep2-migration/diff_goto_baseline.sh` shows no drift, and `migrate_census.sh src/pointer-analysis` never rises.
- Regression and unit tests pass under Bitwuzla and Z3; steps 4-7 add passing/failing test pairs for packed, `pack(n)`, `_Alignas`, union and Rust array cases.
- Mode C for removed branches, the Mode B coverage gate, and an SV-COMP run for steps 3-7.

## Out of scope
- Legacy types in `goto-symex` (`memory_alloc.cpp` writes `alignment`), the frontends, the goto-binary format and `symbolt`'s legacy caches.

## Decisions
- Step 7 uses `symbolt` accessors, not unreflected fields on every type kind.
- Steps 1-3 can start now. Steps 4-7 wait until #13778 and its split PRs (#13896, #13897, #13898, #13899) merge; step 8 comes last.
