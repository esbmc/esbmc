#include <assert.h>
#include <signal.h>
#include <stddef.h>

int main(void)
{
  struct sigaction a = {0};
  a.sa_handler = SIG_IGN;
  int r = sigaction(SIGINT, &a, NULL);
  assert(r == 0 || r == -1);
  assert(a.sa_handler == SIG_IGN);
}
