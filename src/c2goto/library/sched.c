#include <errno.h>
#include <sched.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

// Linux: priorities 1 to 99 for the real-time policies, and 0 for the other.
int sched_get_priority_min(int policy)
{
__ESBMC_HIDE:;
  if (policy == SCHED_FIFO || policy == SCHED_RR)
    return 1;
  if (policy == SCHED_OTHER)
    return 0;
  errno = EINVAL;
  return -1;
}

int sched_get_priority_max(int policy)
{
__ESBMC_HIDE:;
  if (policy == SCHED_FIFO || policy == SCHED_RR)
    return 99;
  if (policy == SCHED_OTHER)
    return 0;
  errno = EINVAL;
  return -1;
}

/* How a process is scheduled is not modelled. */
int sched_getparam(int pid, struct sched_param *param)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  int priority = nondet_int();
  __ESBMC_assume(priority >= 0 && priority <= 99);
  // By address, as older glibc calls the only member __sched_priority.
  *(int *)param = priority;
  return 0;
}

int sched_yield(void)
{
__ESBMC_HIDE:;
  return 0;
}
