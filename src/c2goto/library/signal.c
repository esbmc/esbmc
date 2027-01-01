#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <signal.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Signals are not delivered. These models only write the previous state that
 * the caller asks for. */
int sigprocmask(int how, const sigset_t *set, sigset_t *old)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  if (old)
  {
    sigset_t any;
    *old = any;
  }
  return 0;
}

int sigaction(int sig, const struct sigaction *act, struct sigaction *old)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  if (old)
  {
    struct sigaction any;
    *old = any;
  }
  return 0;
}

/* The text for a signal is up to the implementation. */
char *strsignal(int sig)
{
__ESBMC_HIDE:;
  size_t size = nondet_ulong();
  __ESBMC_assume(size >= 1);
  char *text = __ESBMC_alloca(size);
  text[size - 1] = 0;
  return text;
}
#endif
