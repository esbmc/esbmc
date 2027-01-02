#include <assert.h>
#include <signal.h>
#include <stddef.h>

volatile sig_atomic_t last;

void store(int sig)
{
  last = sig;
}

int main(void)
{
  assert(signal(SIGUSR1, store) == SIG_DFL);
  assert(raise(SIGUSR1) == 0);
  assert(last == SIGUSR1);
  assert(signal(SIGUSR1, SIG_IGN) == store);
  last = 0;
  raise(SIGUSR1);
  assert(last == 0);
  assert(signal(SIGKILL, store) == SIG_ERR);
  raise(SIGTERM);
  assert(0); // not reached: SIGTERM ends the process
  return 0;
}
