#pragma once

#include <util/irep/expr.h>
#include <util/irep/type.h>
#include <util/irep/std_types.h>
#include <util/symtab/symbol.h>
#include <irep2/irep2.h>
#include <vector>

// Shared IREP2 expression-construction helpers for the Python frontend (V.3).
//
// Each helper performs the legacy<->IREP2 round-trip
//   migrate_expr -> build IREP2 node -> migrate_expr_back
// so the frontend emits nodes pre-lowered for the legacy adjust/goto-convert
// seam. They were originally copy-pasted into ~15 translation units; this
// module is the single source of truth.
//
// Two migrate_type round-trip hazards are guarded uniformly:
//   * a dynamically-sized array type (non-constant size) throws get_width
//     downstream, so the relevant helpers fall back to the legacy constructor;
//   * some type attributes are dropped by migrate_type (#cpp_type itself is
//     carried since §10), so the member/index/typecast/dereference helpers
//     restore the exact result type
//     (result.type() = t) -- load-bearing e.g. to keep a 1-char string element
//     distinct from an 8-bit int.
namespace python_expr
{
// A nil type migrates as the empty type, which fails every scalar test.
type2tc scalar_probe_type(const typet &t);

/// Whether @p t is `void *`, the type of a value whose Python type is lost.
bool is_void_pointer(const type2tc &t);
bool is_void_pointer(const typet &t);

// Value of the integer constant `c`, decoded by the signedness of its IREP2
// type. A nil type decodes unsigned.
BigInt constant_int_value(const exprt &c);

// True iff `t` is, or transitively points to/contains, an array whose size is
// nil or non-constant (a dyn-sized array that does not survive migrate_type).
bool contains_dyn_array(const typet &t);

// Store `t` as `sym`'s type IREP2-side, or legacy when `t` holds a
// dyn-sized array (docs/roadmap/scope-python-irep2.md §10.4).
void set_symbol_type(symbolt &sym, const typet &t);

// Store a function type, or a pointer to one, IREP2-side only when the seam
// round-trips it up to an argument's plain `identifier` and `#location`
// (docs/roadmap/scope-python-irep2.md §11.4).
void set_function_type(symbolt &sym, const typet &t);

// Store `t` as `sym`'s type IREP2-side unless migrate_type would lose it: a
// nil type or a dyn-sized array (docs/roadmap/scope-python-irep2.md §10.4).
void set_symbol_type_if_carried(symbolt &sym, const typet &t);

// Symbol reference `sym`.
exprt build_symbol(const symbolt &sym);

// Typecast `from` to type `t`, in IREP2.
expr2tc build_typecast2(const exprt &from, const type2tc &t);

// Typecast `from` to type `t`.
exprt build_typecast(const exprt &from, const typet &t);

// build_typecast without its dyn-array fallback and type restore: only for a
// target type that survives migrate_type unchanged.
exprt build_plain_typecast(const exprt &from, const typet &t);

// `value` as type `type`: unchanged when it already has that type.
exprt cast_to(const exprt &value, const typet &type);

// Address-of an lvalue `obj` (symbol/member/index source).
exprt build_address_of(const exprt &obj);

// A function name used as a value decays to a function pointer, as it already
// does in call-argument position. Storing the code symbol itself aborts
// conversion with "got invalid code for function" (#6640). Non-function
// expressions are returned unchanged.
exprt decay_function_to_pointer(const exprt &value);

// Dereference `ptr` to a value of type `t`, in IREP2. Unlike
// build_dereference, it does not take a type with a dyn-sized array.
expr2tc build_dereference2(const exprt &ptr, const type2tc &t);

// Dereference `ptr` to a value of type `t`.
exprt build_dereference(const exprt &ptr, const typet &t);

// Struct/union member access `base.name : t`. Falls back to the legacy node
// when the source is not a struct/union/symbol value.
exprt build_member(const exprt &base, const irep_idt &name, const typet &t);

// `base.name : t` in IREP2, nil when the source is not a struct/union/symbol
// value.
expr2tc build_member2(const exprt &base, const irep_idt &name, const typet &t);

// `(*obj).field : field_type`, where `obj` is a pointer to a struct.
expr2tc build_deref_member2(
  const exprt &obj,
  const irep_idt &field,
  const type2tc &field_type);
exprt build_deref_member(
  const exprt &obj,
  const irep_idt &field,
  const typet &field_type);

// Array index `arr[idx] : t`. Falls back to the legacy node when the source is
// not an array/vector/symbol value.
exprt build_index(const exprt &arr, const exprt &idx, const typet &t);

// `arr[idx]` with element type taken from the source array's subtype.
exprt build_index(const exprt &arr, const exprt &idx);

// Boolean negation `not op`, `op` a bool-typed value. migrate lowers a legacy
// "not" node to not2tc(migrate(op)), so this is the byte-identical round-trip.
exprt build_not(const exprt &op);

// `a < b` over same-width operands (lessthan2t asserts width consistency).
exprt build_less_than(const exprt &a, const exprt &b);

// `a <= b` over same-width operands (lessthanequal2t asserts width
// consistency).
exprt build_less_equal(const exprt &a, const exprt &b);

// `a > b` over same-width operands (greaterthan2t asserts width consistency).
exprt build_greater_than(const exprt &a, const exprt &b);

// `a >= b` over same-width operands (greaterthanequal2t asserts width
// consistency).
exprt build_greater_equal(const exprt &a, const exprt &b);

// Boolean disjunction `a || b`, both operands bool-typed. migrate lowers a
// legacy binary "or" node to or2tc(migrate(a), migrate(b)), so this is the
// byte-identical round-trip.
exprt build_or(const exprt &a, const exprt &b);

// Boolean conjunction `a && b`, both operands bool-typed. migrate lowers a
// legacy binary "and" node to and2tc(migrate(a), migrate(b)), so this is the
// byte-identical round-trip.
exprt build_and(const exprt &a, const exprt &b);

// The left-nested `((a || b) || c) ...` and `((a && b) && c) ...` over one or
// more bool-typed operands.
exprt build_or(const std::vector<exprt> &ops);
exprt build_and(const std::vector<exprt> &ops);

// Boolean exclusive-or `a ^ b`, both operands bool-typed. migrate lowers a
// legacy binary "xor" node to xor2tc(migrate(a), migrate(b)), so this is the
// byte-identical round-trip. Not to be confused with `bitxor` -- a bool-typed
// bitxor2t is malformed and crashes the Bitwuzla BV encoder (GitHub #4548).
exprt build_xor(const exprt &a, const exprt &b);

// The rounding mode of the program, for an IEEE node.
expr2tc rounding_mode();

// `a + b : t` over same-width operands (add2t asserts width consistency).
exprt build_add(const exprt &a, const exprt &b, const typet &t);

// `a - b : t` over same-width operands (sub2t asserts width consistency).
exprt build_sub(const exprt &a, const exprt &b, const typet &t);

// `a % b : t` over same-width operands (modulus2t asserts width consistency).
exprt build_mod(const exprt &a, const exprt &b, const typet &t);

// `a * b : t` over same-width operands (mul2t asserts width consistency).
exprt build_mul(const exprt &a, const exprt &b, const typet &t);

// `index < 0 || index >= length`, over operands of one signed type.
expr2tc build_out_of_range2(const expr2tc &index, const expr2tc &length);

// Equality `a == b` over same-typed operands. migrate lowers a legacy
// "=" node to equality2tc(migrate(a), migrate(b)), so this is the
// byte-identical round-trip.
exprt build_equal(const exprt &a, const exprt &b);

// Inequality `a != b` over same-typed operands. migrate lowers a legacy
// "notequal" node to notequal2tc(migrate(a), migrate(b)), so this is the
// byte-identical round-trip.
exprt build_notequal(const exprt &a, const exprt &b);

// Ternary select `cond ? then : else_`. The if2t invariant requires both
// branches to share the result type kind, so this falls back to the legacy
// node when the branch types diverge (or contain a dyn-sized array that does
// not round-trip). On the common matching-branch path it is the byte-identical
// round-trip.
exprt build_if(const exprt &cond, const exprt &then_, const exprt &else_);

// Struct value `{ members... } : t`, one member per component of `t`.
exprt build_struct(const typet &t, const std::vector<exprt> &members);

// Expression-context call `fn(args...) : return_type`, in IREP2. Unlike
// build_call_expr, it does not take a type with a dyn-sized array.
expr2tc build_call_expr2(
  const symbolt &fn,
  const type2tc &return_type,
  const std::vector<exprt> &args);

// Expression-context call `fn(args...) : return_type`, fn a function symbol.
exprt build_call_expr(
  const symbolt &fn,
  const typet &return_type,
  const std::vector<exprt> &args);

// Expression-context call `fn_id(args...) : return_type`, the callee referenced
// by name with a placeholder code type.
exprt build_call_expr(
  const irep_idt &fn_id,
  const typet &return_type,
  const std::vector<exprt> &args);

// As build_call_expr2, for a callee that is already built.
expr2tc build_call2(
  const exprt &callee,
  const type2tc &return_type,
  const std::vector<exprt> &args);

// As above, with operands in IREP2; `location` is the call's own.
expr2tc build_call2(
  const expr2tc &callee,
  const type2tc &return_type,
  const std::vector<expr2tc> &args,
  const locationt &location);

// Expression-context call `callee(args...) : return_type`, callee an already
// built function expression (e.g. a by-name symbol carrying a code_typet).
exprt build_call(
  const exprt &callee,
  const typet &return_type,
  const std::vector<exprt> &args);
} // namespace python_expr
