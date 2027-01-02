#include <stdlib.h>

int main(void)
{
  char *p = calloc(2, 1);
  if (!p)
    return 0;
  p[0] = 5;
  __ESBMC_assert(p[1] != 0, "p[1] is not 0");
  return 0;
}
