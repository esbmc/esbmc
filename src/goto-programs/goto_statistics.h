#ifndef ESBMC_GOTO_PROGRAMS_GOTO_STATISTICS_H
#define ESBMC_GOTO_PROGRAMS_GOTO_STATISTICS_H

#include <goto-programs/goto_functions.h>

struct goto_statisticst
{
  size_t user_loops = 0;
  size_t library_loops = 0;
};

goto_statisticst collect_goto_statistics(const goto_functionst &functions);

void print_goto_statistics(const goto_statisticst &stats);

#endif
