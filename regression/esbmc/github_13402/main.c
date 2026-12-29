#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  char *p = malloc(4);
  char *r = malloc(4);
  if (!p || !r)
    return 0;
  uintptr_t live = *(uintptr_t *)&p;
  free(r);
  char *q = malloc(4);
  if (!q)
    return 0;
  __ESBMC_assert(*(uintptr_t *)&q != live, "q is not at the live address");
  free(q);
  free(p);
  return 0;
}
