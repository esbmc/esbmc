#ifndef CPROVER_ANALYSES_RECAST_FUNCTIONS_H
#define CPROVER_ANALYSES_RECAST_FUNCTIONS_H

#include <goto-programs/goto_functions.h>
#include <set>

/// Those of @p taken, functions whose address is taken, that a pointer of a
/// type they do not fit may hold, since @p goto_functions casts their address,
/// a pointer that may hold it, or a pointer to an object it may be stored in.
std::set<irep_idt> recast_functions(
  const goto_functionst &goto_functions,
  const std::set<irep_idt> &taken,
  const namespacet &ns);

#endif
