#pragma once

#include <goto-programs/goto_functions.h>
#include <util/symtab/namespace.h>

#include <string>

struct static_race_resultt
{
  bool race_free = false;
  /// Why the check could not decide, with a location; empty when race_free.
  std::string reason;
};

/// Decides data-race freedom on the GOTO program before any unwinding, so a
/// loop of any length is no obstacle (#10990, phase 5 item 1). Sound and
/// incomplete: race_free only when every pair of conflicting accesses to a
/// shared object from code that can run concurrently is ordered by thread
/// creation and join in main, or holds a common mutex named by a constant
/// address, or lies in atomic sections in both threads. Anything it cannot
/// decide exactly gives a reason instead:
///  - threads are created only by pthread_create in main or a function main
///    reaches by direct calls, with a constant start routine; a creation
///    inside a loop, or in a function that may run more than once, starts any
///    number of instances. A join ends a thread only when its id is a local
///    of main that exactly one creation in main, outside loops, writes.
///  - shared objects are user globals and static locals, each array or
///    struct one object; _Atomic objects take part in no race, and a thread
///    call reads no object through its arguments. A dereference is followed
///    only through a pointer parameter or automatic pointer variable whose
///    every value is the address of such an object, or of an automatic
///    variable that no pthread_create receives.
///  - a call through a function pointer, a call that passes a pointer to a
///    function without a body, and thread calls that run code the check
///    does not follow (pthread_once, C11 threads) are not decided. Inline
///    assembly is dropped by the frontend, as for every other check.
///  - an index or pointer offset stays inside the object it starts from, so
///    race freedom holds for executions without out-of-bounds accesses.
///  - only C: a C++ main has another name, so C++ is never decided.
static_race_resultt
static_race_check(const goto_functionst &goto_functions, const namespacet &ns);
