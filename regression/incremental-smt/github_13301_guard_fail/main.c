#include <stdlib.h>
_Bool nondet_bool(void);
int main(void)
{
  char *p = calloc(2, 1);
  if (!p)
    return 0;
  p[0] = 5;
  int x = 0;
  if (nondet_bool())
    x = 1;
  __ESBMC_assert(p[1] != 0 || x > 1, "p[1] is not 0");
  return 0;
}
