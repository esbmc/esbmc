#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <sys/time.h>

/* The program's struct timeval can differ from that of this file in the type of
 * tv_usec, so write through a struct that it cannot redefine. */
struct __esbmc_timer
{
  struct
  {
    time_t sec;
    long usec;
  } interval, value;
};

static _Bool __esbmc_is_timer(int which)
{
__ESBMC_HIDE:;
  if (which == ITIMER_REAL || which == ITIMER_VIRTUAL || which == ITIMER_PROF)
    return 1;
  errno = EINVAL;
  return 0;
}

/* A timer is not modelled, nor the signal it sends: one that is read has any
 * value. */
int getitimer(int which, struct itimerval *value)
{
__ESBMC_HIDE:;
  if (!__esbmc_is_timer(which))
    return -1;
  struct __esbmc_timer any;
  __ESBMC_assume(any.interval.sec >= 0 && any.value.sec >= 0);
  __ESBMC_assume(any.interval.usec >= 0 && any.interval.usec < 1000000);
  __ESBMC_assume(any.value.usec >= 0 && any.value.usec < 1000000);
  *(struct __esbmc_timer *)value = any;
  return 0;
}

int setitimer(
  int which,
  const struct itimerval *__restrict value,
  struct itimerval *__restrict old)
{
__ESBMC_HIDE:;
  if (!__esbmc_is_timer(which))
    return -1;
  // POSIX: fails for microseconds that are not below a second, among others.
  if (nondet_bool())
  {
    errno = EINVAL;
    return -1;
  }
  if (!old)
    return 0;
  return getitimer(which, old);
}
#endif
