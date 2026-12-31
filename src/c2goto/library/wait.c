#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <sys/types.h>
#  include <sys/resource.h>
#  include <sys/wait.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* Which children exist and how they ended is not modelled. */
pid_t waitpid(pid_t pid, int *status, int options)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  // With WNOHANG, 0 says that no child has changed its state yet.
  if ((options & WNOHANG) && nondet_bool())
    return 0;
  if (status)
    *status = nondet_int();
  if (pid > 0)
    return pid;
  pid_t child = nondet_int();
  __ESBMC_assume(child > 0);
  return child;
}

pid_t wait(int *status)
{
__ESBMC_HIDE:;
  return waitpid(-1, status, 0);
}

pid_t wait4(pid_t pid, int *status, int options, struct rusage *usage)
{
__ESBMC_HIDE:;
  pid_t child = waitpid(pid, status, options);
  if (child > 0 && usage)
    __ESBMC_assume(getrusage(RUSAGE_CHILDREN, usage) == 0);
  return child;
}

pid_t wait3(int *status, int options, struct rusage *usage)
{
__ESBMC_HIDE:;
  return wait4(-1, status, options, usage);
}

int waitid(idtype_t type, id_t id, siginfo_t *info, int options)
{
__ESBMC_HIDE:;
  if (nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  if (info)
  {
    siginfo_t any;
    // With WNOHANG, 0 says that no child has changed its state yet.
    if ((options & WNOHANG) && nondet_bool())
      any.si_signo = any.si_pid = 0;
    else
    {
      any.si_signo = SIGCHLD;
      __ESBMC_assume(any.si_pid > 0);
    }
    *info = any;
  }
  return 0;
}
#endif
