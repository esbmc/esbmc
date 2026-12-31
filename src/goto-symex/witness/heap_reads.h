#ifndef CPROVER_GOTO_SYMEX_WITNESS_HEAP_READS_H
#define CPROVER_GOTO_SYMEX_WITNESS_HEAP_READS_H

#include <goto-symex/equation/symex_target_equation.h>
#include <irep2/irep2.h>
#include <solvers/smt/smt_conv.h>
#include <vector>

/// The parts of heap and alloca objects that the run in the solver's model
/// reads before anything writes them, e.g. `p[4000]` or `p->next`: what they
/// hold is an input of the run. A run that agrees with it on these and on its
/// nondets reads the same values throughout.
std::vector<expr2tc> uninitialised_heap_reads(
  const symex_target_equationt &target,
  smt_convt &smt_conv);

#endif
