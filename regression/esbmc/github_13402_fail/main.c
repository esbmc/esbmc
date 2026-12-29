#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = *(uintptr_t *)&p;
  free(p);
  char *q = malloc(4);
  if (!q)
    return 0;
  __ESBMC_assert(*(uintptr_t *)&q != old, "q is not at the freed address");
  free(q);
  return 0;
}
