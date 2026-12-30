#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <unistd.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* The time that is left if a signal ends the wait. */
unsigned int sleep(unsigned int seconds)
{
__ESBMC_HIDE:;
  unsigned int left = nondet_uint();
  __ESBMC_assume(left <= seconds);
  return left;
}

int usleep(useconds_t microseconds)
{
__ESBMC_HIDE:;
  if (nondet_bool())
    return 0;
  __ESBMC_fail_errno();
  return -1;
}

int pause(void)
{
__ESBMC_HIDE:;
  // Returns only after a signal.
  __ESBMC_fail_errno();
  return -1;
}
#endif
