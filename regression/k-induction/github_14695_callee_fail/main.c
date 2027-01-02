// sprintf writes b through the parameter of a callee.
#include <stdio.h>

static void put(char *d)
{
  sprintf(d, "%d", 7);
}

int main(void)
{
  char b[4] = "0";
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      put(b);
    if (i == 20)
      __ESBMC_assert(b[0] == '0', "b is unchanged");
    i++;
  }
  return 0;
}
