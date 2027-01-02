#if defined(__unix__) || defined(__APPLE__) || defined(__MACH__)
#  include <errno.h>
#  include <signal.h>
#  include <stdlib.h>

// Sets errno to any positive value (io.c).
void __ESBMC_fail_errno(void);

/* What the program does on each signal: a null pointer stands for SIG_DFL.
 * Only raise() delivers a signal. */
static void (*__esbmc_handlers[NSIG])(int);
/* The handlers that take three arguments (SA_SIGINFO), or null. */
static void (*__esbmc_info_handlers[NSIG])(int, siginfo_t *, void *);
/* Whether a signal goes back to SIG_DFL once it is raised (SA_RESETHAND). */
static _Bool __esbmc_one_shot[NSIG];

static _Bool __esbmc_no_handler_for(int sig)
{
__ESBMC_HIDE:;
  return sig <= 0 || sig >= NSIG || sig == SIGKILL || sig == SIGSTOP;
}

void (*signal(int sig, void (*handler)(int)))(int)
{
__ESBMC_HIDE:;
  if (__esbmc_no_handler_for(sig) || handler == SIG_ERR)
  {
    errno = EINVAL;
    return SIG_ERR;
  }
  __ESBMC_atomic_begin();
  void (*old)(int) = __esbmc_info_handlers[sig]
                       ? (void (*)(int))__esbmc_info_handlers[sig]
                       : __esbmc_handlers[sig];
  __esbmc_handlers[sig] = handler;
  __esbmc_info_handlers[sig] = 0;
  __esbmc_one_shot[sig] = 0;
  __ESBMC_atomic_end();
  return old;
}

/* Whether SIG_DFL ends the process. A stopped process goes on later. */
static _Bool __esbmc_ends_process(int sig)
{
__ESBMC_HIDE:;
  switch (sig)
  {
  case SIGCHLD:
  case SIGCONT:
  case SIGSTOP:
  case SIGTSTP:
  case SIGTTIN:
  case SIGTTOU:
  case SIGURG:
  case SIGWINCH:
#  ifdef __APPLE__
  case SIGINFO:
  case SIGIO:
#  endif
    return 0;
  default:
    return 1;
  }
}

/* A blocked signal is still raised: the mask is not modelled. */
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
  if (sig <= 0 || sig >= NSIG || nondet_bool())
  {
    __ESBMC_fail_errno();
    return -1;
  }
  struct sigaction any;
  __ESBMC_atomic_begin();
  if (__esbmc_info_handlers[sig])
  {
    any.sa_sigaction = __esbmc_info_handlers[sig];
    any.sa_flags |= SA_SIGINFO;
  }
  else
  {
    any.sa_handler = __esbmc_handlers[sig];
    any.sa_flags &= ~SA_SIGINFO;
  }
  if (act)
  {
    _Bool info = (act->sa_flags & SA_SIGINFO) != 0;
    __esbmc_info_handlers[sig] = info ? act->sa_sigaction : 0;
    __esbmc_handlers[sig] = info ? 0 : act->sa_handler;
    __esbmc_one_shot[sig] = (act->sa_flags & SA_RESETHAND) != 0;
  }
  __ESBMC_atomic_end();
  if (old)
    *old = any;
  return 0;
}

/* Runs the handler before it returns, as POSIX asks. */
int raise(int sig)
{
__ESBMC_HIDE:;
  if (sig < 0 || sig >= NSIG)
  {
    errno = EINVAL;
    return -1;
  }
  if (sig == 0)
    return 0;
  __ESBMC_atomic_begin();
  void (*handler)(int) = __esbmc_handlers[sig];
  void (*info_handler)(int, siginfo_t *, void *) = __esbmc_info_handlers[sig];
  if (__esbmc_one_shot[sig])
  {
    __esbmc_handlers[sig] = 0;
    __esbmc_info_handlers[sig] = 0;
  }
  __ESBMC_atomic_end();
  if (info_handler)
  {
    siginfo_t info;
    info.si_signo = sig;
    info_handler(sig, &info, 0);
    return 0;
  }
  if (handler == SIG_IGN)
    return 0;
  if (handler != SIG_DFL)
  {
    handler(sig);
    return 0;
  }
  if (__esbmc_ends_process(sig))
    abort();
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
