#include <assert.h>
#include <signal.h>
#include <stddef.h>

volatile sig_atomic_t last;

void store(int sig, siginfo_t *info, void *context)
{
  last = info->si_signo;
}

int main(void)
{
  struct sigaction action, old;
  sigemptyset(&action.sa_mask);
  action.sa_flags = SA_SIGINFO;
  action.sa_sigaction = store;
  if (sigaction(SIGUSR1, &action, NULL) != 0)
    return 1;
  raise(SIGUSR1);
  assert(last == SIGUSR1);

  action.sa_flags = 0;
  action.sa_handler = SIG_IGN;
  if (sigaction(SIGUSR1, &action, &old) != 0)
    return 1;
  assert((old.sa_flags & SA_SIGINFO) && old.sa_sigaction == store);
  last = 0;
  raise(SIGUSR1);
  assert(last == 0);

  action.sa_flags = SA_SIGINFO | SA_RESETHAND;
  action.sa_sigaction = store;
  if (sigaction(SIGWINCH, &action, NULL) != 0)
    return 1;
  raise(SIGWINCH);
  assert(last == SIGWINCH);
  last = 0;
  raise(SIGWINCH); // ignored by default
  assert(last == 0);
  return 0;
}
