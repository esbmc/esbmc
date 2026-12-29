#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <signal.h>
#  include <sys/times.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* The members of these types differ between systems, so each is written as a
 * whole. */
clock_t times(struct tms *buffer)
{
__ESBMC_HIDE:;
  clock_t elapsed = nondet_long();
  if (elapsed == (clock_t)-1)
  {
    __ESBMC_fail_errno();
    return elapsed;
  }
  // Linux takes a null pointer.
  if (buffer)
  {
    struct tms any;
    *buffer = any;
  }
  return elapsed;
}

int sigpending(sigset_t *set)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  sigset_t any;
  *set = any;
  return 0;
}

/* Returns the error instead of setting errno. */
int sigwait(const sigset_t *__restrict set, int *__restrict number)
{
__ESBMC_HIDE:;
  int error = nondet_int();
  __ESBMC_assume(error >= 0);
  if (error)
    return error;
  int signal = nondet_int();
  __ESBMC_assume(signal > 0);
  *number = signal;
  return 0;
}
#endif
