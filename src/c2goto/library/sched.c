#include <errno.h>
#include <pthread.h>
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

/* How a thread is scheduled does not restrict its interleavings. */
int pthread_getschedparam(
  pthread_t thread,
  int *__restrict policy,
  struct sched_param *__restrict param)
{
__ESBMC_HIDE:;
  int error = nondet_int();
  if (error > 0)
    return error;
  int chosen = nondet_int(), priority = nondet_int();
  __ESBMC_assume(
    chosen == SCHED_OTHER || chosen == SCHED_FIFO || chosen == SCHED_RR);
  __ESBMC_assume(
    priority >= sched_get_priority_min(chosen) &&
    priority <= sched_get_priority_max(chosen));
  *policy = chosen;
  param->sched_priority = priority;
  return 0;
}

int pthread_setschedparam(
  pthread_t thread,
  int policy,
  const struct sched_param *param)
{
__ESBMC_HIDE:;
  (void)param->sched_priority;
  int error = nondet_int();
  return error > 0 ? error : 0;
}
