#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <sys/time.h>

/* A timer is not modelled, nor the signal it sends: one that is read has any
 * value. */
int getitimer(int which, struct itimerval *value)
{
__ESBMC_HIDE:;
  if (which != ITIMER_REAL && which != ITIMER_VIRTUAL && which != ITIMER_PROF)
  {
    errno = EINVAL;
    return -1;
  }
  struct itimerval any;
  *value = any;
  return 0;
}

int setitimer(
  int which,
  const struct itimerval *__restrict value,
  struct itimerval *__restrict old)
{
__ESBMC_HIDE:;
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
