#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <limits.h>
#  include <unistd.h>

/* The limits of the system are any numbers, but a limit does not change while
 * the program runs. A name without a limit gives -1 and leaves errno alone. */
__attribute__((annotate("__ESBMC_inf_size"))) static long __esbmc_limit[1];
__attribute__((
  annotate("__ESBMC_inf_size"))) static _Bool __esbmc_limit_read[1];

long sysconf(int name)
{
__ESBMC_HIDE:;
  if (name < 0)
  {
    errno = EINVAL;
    return -1;
  }
  __ESBMC_atomic_begin();
  if (!__esbmc_limit_read[name])
  {
    long any = nondet_long();
    __ESBMC_assume(any >= -1);
    // Every system has pages, clock ticks and a processor.
    if (
      name == _SC_PAGESIZE || name == _SC_CLK_TCK ||
      name == _SC_NPROCESSORS_CONF || name == _SC_NPROCESSORS_ONLN)
      __ESBMC_assume(any > 0);
    __esbmc_limit[name] = any;
    __esbmc_limit_read[name] = 1;
  }
  long limit = __esbmc_limit[name];
  __ESBMC_atomic_end();
  return limit;
}

int getpagesize(void)
{
__ESBMC_HIDE:;
  long page = sysconf(_SC_PAGESIZE);
  __ESBMC_assume(page <= INT_MAX);
  return page;
}
#endif
