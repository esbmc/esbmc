#include <assert.h>
#include <signal.h>
#include <sys/times.h>
int main(void)
{
  struct tms t;
  sigset_t set;
  int n = 0;
  clock_t before = times(&t);
  sigemptyset(&set);
  if (sigwait(&set, &n) == 0)
    assert(n > 0);
  else
    assert(n == 0);
  n = sigpending(&set);
  assert(n == 0 || n == -1);
}
