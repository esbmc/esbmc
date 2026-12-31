#pragma once

#include <irep2/irep2_type.h>
#include <util/irep/irep.h>

class namespacet;
class typet;

typet none_type();

typet any_type();

// The Optional<T> struct the Python frontend's build_optional_type makes.
bool is_optional_struct(const type2tc &type);

/// The T of the Optional<T> struct @p optional.
const type2tc &optional_value_type(const type2tc &optional);

/// The Optional struct @p value is, or points to, or nil.
expr2tc python_optional_struct(const expr2tc &value, const namespacet &ns);

/// Whether @p value is None, or nil when its type cannot hold None.
expr2tc python_none_check(const expr2tc &value, const namespacet &ns);

// True when an annotation admits no isinstance check: missing, Any, an
// unresolved type, or Optional.
bool should_skip_type_assertion(const type2tc &annotated_type);

// Classification of Python "internal model aggregate" struct types.
//
// The Python frontend lowers a handful of built-in container/union types to
// plain structs whose representation and lifetime are managed by the
// operational model rather than by user code: tuples, dicts and typing
// Optional unions. These must be distinguished from user-defined Python class
// instances, which behave like ordinary garbage-collected objects.
//
// Historically the distinction was recovered by substring-matching the struct
// tag (e.g. tag.find("dict_") != npos, tag.rfind("tag-tuple", 0) == 0). That
// is brittle -- a user class named "dict_node" matches "dict_" -- and the
// literal tag spellings were duplicated across the frontend and goto-symex
// behind a "keep in sync" comment. Instead, each aggregate type is stamped
// with an explicit kind attribute at creation time and every consumer reads it
// back. The attribute lives on the (old-irep) struct type, survives
// symbol-table storage and namespacet::follow, and is read both by the Python
// frontend (dunder dispatch, list object-ref) and by goto-symex (object GC
// lifetime).
//
// The "#"-prefixed name routes to the irep comment slot, so the stamp does not
// perturb type identity (irept::operator== ignores comments) -- existing
// type-equality and symbol-matching logic is unaffected. The flip side is that
// the kind is preserved only across copies / follow: rebuilding a type from its
// tag and components drops it. All tuple/dict/Optional types are produced by
// the factory functions in this frontend (which both tag and stamp), and the
// consumers read the factory-produced type by copy, so this holds today; a new
// code path that reconstructs one of these structs by hand must re-stamp it.
#define PYTHON_AGGREGATE_ATTR "#python_aggregate"

// Marks the null void* the frontend returns for a method call it could not
// resolve to a class. The value is only a placeholder: reading it as a
// truthiness test would prove `not call()` from an inference gap, so the `not`
// arm replaces a tagged operand with a nondet bool. Every other use keeps the
// constant, whose folding is what stops method-heavy programs from blowing up.
#define PYTHON_UNRESOLVED_CALL_ATTR "#python_unresolved_call"

// Marks a dict keys view, which is set-like and so compares with a set by
// content. It must be stamped where `d.keys()` is lowered: by the time the
// comparison sees it, it is a bare `keys` member indistinguishable from the
// items placeholder or from a user attribute of that name.
#define PYTHON_KEYS_VIEW_ATTR "#python_keys_view"

/// Marks the placeholder `dict.items()` view. Its elements are the dict's
/// *keys*, not (key, value) tuples, so it is neither a plain list nor usable as
/// the set-like view Python says it is -- comparisons against it are refused
/// rather than answered from the placeholder's contents (#7553).
#define PYTHON_ITEMS_VIEW_ATTR "#python_items_view"

// Stamp a Python internal-aggregate kind ("tuple", "dict", "optional") onto a
// freshly created struct type.
void set_python_aggregate_kind(typet &type, const irep_idt &kind);

// Return the stamped kind, or an empty id for user class instances / non-Python
// structs.
irep_idt python_aggregate_kind(const typet &type);

// True for tuple / dict / Optional model aggregates; false for user-defined
// Python class instances.
bool is_python_internal_aggregate(const typet &type);
