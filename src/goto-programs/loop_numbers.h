#ifndef CPROVER_CBMC_LOOP_IDS_H
#define CPROVER_CBMC_LOOP_IDS_H

#include <goto-programs/goto_functions.h>
#include <string>
#include <utility>

/// The function name and loop index by which --show-loops and --unwindsetname
/// know the loop that back_edge closes. `position` counts the back edges before
/// it in `function`.
std::pair<std::string, unsigned> loop_name(
  const goto_programt::instructiont &back_edge,
  const irep_idt &function,
  unsigned position);

void show_loop_numbers(const goto_functionst &goto_functions);

void show_loop_numbers(
  const goto_programt &goto_program,
  const std::string &function_name);

#endif
