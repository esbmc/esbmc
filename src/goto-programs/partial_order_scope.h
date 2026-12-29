#pragma once

#include <goto-programs/goto_functions.h>
#include <util/symtab/namespace.h>

#include <map>
#include <set>
#include <vector>

/// Whether the user code in \p goto_functions stays inside what the
/// --partial-order prototype handles (#10990): shared globals that are
/// scalars, pointers to globals, or arrays and structs of scalars, threads
/// created with a null argument, and
/// pthread create, join, exit, once, mutex and condition-variable calls, and
/// semaphores other than sem_timedwait. The
/// operational models are not checked. With \p deadlocks, also rejects the
/// waits it cannot tell from a failed assumption, such as pthread_once and
/// semaphores.
/// Logs the first construct outside that scope.
bool partial_order_in_scope(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  bool deadlocks);

/// Whether \p fn, named \p name, is user code rather than an operational
/// model.
bool is_partial_order_user_function(
  const irep_idt &name,
  const goto_functiont &fn);

/// Whether \p name is a user global whose accesses --partial-order records
/// as events. The operational model's own state is not one.
bool is_partial_order_global(const namespacet &ns, const irep_idt &name);

/// The locals and parameters whose address may reach a thread argument or a
/// shared global pointer, also through local pointers and parameters. Their
/// accesses are events, named by the local, as a global's are.
std::set<irep_idt> partial_order_shared_locals(
  const goto_functionst &goto_functions,
  const namespacet &ns);

/// The user globals of number type that no code changes after __ESBMC_main
/// assigns their initialisers: none assigns them elsewhere or takes their
/// address. Every thread reads the initial value, so they are not events and
/// symex propagates them, as a loop bound needs.
std::set<irep_idt> partial_order_constant_globals(
  const goto_functionst &goto_functions,
  const namespacet &ns);

/// Whether user code in \p goto_functions calls \p callee, or a C11 call
/// whose model calls it.
bool partial_order_calls(
  const goto_functionst &goto_functions,
  const std::string &callee);

/// Whether \p t is a mutex, spinlock or rwlock, whose state the operational
/// model keeps and LOCK and UNLOCK events order.
bool is_mutex_type(const type2tc &t);

/// The types of the globals --partial-order handles: scalars, and arrays,
/// structs and unions of them. An array, a struct or a union is one object;
/// an assignment to an element or a field updates it. With \p locks, a
/// struct's fields may also be mutexes, spinlocks, rwlocks or condition
/// variables, and with \p pointers, pointers.
bool is_partial_order_type(
  const type2tc &t,
  bool locks = false,
  bool pointers = false);

/// is_partial_order_type with locks and pointers, or a pointer. Symex tracks
/// the values of a global pointer, and of a pointer field of a global struct,
/// by partial_order_pointer_name.
bool is_partial_order_global_type(const type2tc &t);

/// The pointers \p object holds: itself if it is a pointer, else its pointer
/// fields and elements, those of its nested structs, unions and arrays
/// included, as members of it and as element 0 of each array, which stands
/// for them all.
std::vector<expr2tc> partial_order_pointers_in(const expr2tc &object);

/// The name of \p pointer, a global pointer or a pointer field or element
/// of a global, by which symex tracks the values assigned to it. All of an
/// array's elements share one name, as they share one value set.
irep_idt partial_order_pointer_name(const expr2tc &pointer);

/// The values assigned to each shared global pointer, its initialiser
/// included, by the pointer's name, that are null, a global's address or
/// unknown. Symex collects what the others point to as it runs.
std::map<irep_idt, std::vector<expr2tc>> partial_order_pointer_values(
  const goto_functionst &goto_functions,
  const namespacet &ns);
