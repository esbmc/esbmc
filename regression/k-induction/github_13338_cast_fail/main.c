#include <stdint.h>
#include <stdlib.h>

uintptr_t nondet_uintptr(void);

int main(void)
{
  uintptr_t n = nondet_uintptr();
  char *x = (char *)n;
  char *p = malloc(4);
  if (!p)
    return 0;
  __ESBMC_assume((uintptr_t)p == n);
  free(p);
  char *q = malloc(4);
  if (!q)
    return 0;
  __ESBMC_assert(q != x, "q is not at the freed address");
  free(q);
  return 0;
}
