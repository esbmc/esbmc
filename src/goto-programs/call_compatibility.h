#ifndef CPROVER_GOTO_PROGRAMS_CALL_COMPATIBILITY_H
#define CPROVER_GOTO_PROGRAMS_CALL_COMPATIBILITY_H

#include <irep2/irep2_type.h>
#include <util/symtab/namespace.h>

/// Whether calls through @p type must pass exactly its parameters. A C
/// prototype fixes them even when there are none, as in `int (*)(void)`; an
/// unprototyped `int (*)()` or a variadic type does not (#40).
bool fixes_arity(const code_type2t &type);

/// Whether a function of type `candidate` may be called through a pointer to
/// `declared_type`; follows CBMC's remove_function_pointers. An unprototyped
/// `void (*)()` matches any target (regression/esbmc/function_deref_{2,3,4});
/// in C, a prototyped `void (*)(void)` does not. Return types are compared only
/// in C, and only an integer against a floating-point type, so the common casts
/// between void* and typed pointers still match.
bool function_is_type_compatible(
  const code_type2t &declared_type,
  const code_type2t &candidate,
  const namespacet &ns);

#endif
