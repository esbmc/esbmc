#pragma once

#include <goto-programs/goto_functions.h>
#include <util/config/options.h>
#include <util/symtab/namespace.h>

#include <string>

struct static_reachability_resultt
{
  bool unreachable = false;
  /// Why the check could not decide, with a location; empty when unreachable.
  std::string reason;
};

/// Decides on the GOTO program, before any unwinding, whether every claim
/// holds: an interval fixpoint from the entry prunes the branches the ranges
/// of scalar variables contradict, and the claims are those it still reaches.
/// Sound and incomplete:
///  - an assertion that may fail, or a call of __ESBMC_unreachable, that the
///    fixpoint reaches gives a reason instead of a proof.
///  - a call through a function pointer may enter every function whose address
///    is taken, with unknown arguments and an unknown result.
///  - a write through a pointer changes every variable whose address is taken,
///    so the proof assumes that accesses stay inside their object.
///  - programs that may create threads are not decided. Inline assembly is
///    dropped by the frontend, as for every other check.
///  - claims that symex adds, such as pointer checks, are not covered.
static_reachability_resultt static_reachability_check(
  const goto_functionst &goto_functions,
  const namespacet &ns,
  const optionst &options);
