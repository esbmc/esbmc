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

/// Whether user code in \p goto_functions calls pthread_cancel.
bool partial_order_cancels(const goto_functionst &goto_functions);

/// Whether \p t is a mutex, spinlock or rwlock, whose state the operational
/// model keeps and LOCK and UNLOCK events order.
bool is_mutex_type(const type2tc &t);

/// The types of the globals --partial-order handles: scalars, and arrays and
/// structs of them. An array or a struct is one object; an assignment to an
/// element or a field updates it. With \p locks, a struct's fields may also
/// be mutexes, spinlocks, rwlocks or condition variables, and with
/// \p pointers, pointers.
bool is_partial_order_type(
  const type2tc &t,
  bool locks = false,
  bool pointers = false);

/// is_partial_order_type with locks and pointers, or a pointer. Symex tracks
/// the values of a global pointer, and of a pointer field of a global struct,
/// by partial_order_pointer_name.
bool is_partial_order_global_type(const type2tc &t);

/// The pointers \p object holds: itself if it is a pointer, else its pointer
/// fields, those of its nested structs included, as members of it.
std::vector<expr2tc> partial_order_pointers_in(const expr2tc &object);

/// The name of \p pointer, a global pointer or a pointer field of a global
/// struct, by which symex tracks the values assigned to it.
irep_idt partial_order_pointer_name(const expr2tc &pointer);

/// The values assigned to each shared global pointer, its initialiser
/// included, by the pointer's name, that are null, a global's address or
/// unknown. Symex collects what the others point to as it runs.
std::map<irep_idt, std::vector<expr2tc>> partial_order_pointer_values(
  const goto_functionst &goto_functions,
  const namespacet &ns);
