#pragma once

#include <__esbmc/stddefs.h>

__ESBMC_C_CPP_BEGIN

/* Scheduling policies, with the values of Linux. */
#define SCHED_OTHER 0
#define SCHED_FIFO 1
#define SCHED_RR 2

struct sched_param
{
  int sched_priority;
};

/* pid_t is an int. It is not named here, since <sys/types.h> of some systems
 * clashes with our other headers. */
int sched_yield(void);
int sched_get_priority_min(int policy);
int sched_get_priority_max(int policy);
int sched_getscheduler(int pid);
int sched_setscheduler(int pid, int policy, const struct sched_param *param);
int sched_getparam(int pid, struct sched_param *param);
int sched_setparam(int pid, const struct sched_param *param);

__ESBMC_C_CPP_END
