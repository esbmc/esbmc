// asprintf stores the address of its buffer in p.
#define _GNU_SOURCE
#include <stdio.h>

int main(void)
{
  char *p = 0;
  unsigned i = 0;
  while (1)
  {
    if (i == 10)
      asprintf(&p, "%d", 7);
    if (i == 20)
      __ESBMC_assert(p == 0, "p is unchanged");
    i++;
  }
  return 0;
}
