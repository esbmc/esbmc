// A callee's sprintf writes a global buffer, and its result is used.
#include <stdio.h>

char b[4] = "0";

static int put(void)
{
  return sprintf(b, "%d", 7);
}

int main(void)
{
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      put();
    if (i == 20)
      __ESBMC_assert(b[0] == '0', "b is unchanged");
    i++;
  }
  return 0;
}
