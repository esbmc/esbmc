#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

char *strsignal(int sig);

int main(void)
{
  char *name = ttyname(0);
  if (name)
    (void)name[0];
  name = getlogin();
  if (name)
    (void)name[0];
  (void)strsignal(2)[0];
  name = tempnam("/tmp", "a");
  if (name)
    assert(name[0] != 0);
  free(name);
  return 0;
}
