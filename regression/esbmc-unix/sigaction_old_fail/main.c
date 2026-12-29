#include <assert.h>
#include <signal.h>
#include <stddef.h>

int main(void)
{
  struct sigaction old = {0};
  old.sa_handler = SIG_IGN;
  if (sigaction(SIGINT, NULL, &old) == 0)
    // the call writes the present action, here the default one
    assert(old.sa_handler == SIG_IGN);
}
