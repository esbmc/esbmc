#include <assert.h>
#include <signal.h>

int *volatile target;

void write_target(int sig)
{
  *target = sig;
}

int main(void)
{
  signal(SIGUSR1, write_target);
  raise(SIGUSR1);
  return 0;
}
