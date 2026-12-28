#include <stdint.h>
#include <stdlib.h>
#include <string.h>

uintptr_t nondet_uintptr(void);

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = nondet_uintptr(), new;
  __ESBMC_assume(old == (uintptr_t)p);
  free(p);
  char *q = malloc(4);
  if (!q)
    return 0;
  memcpy(&new, &q, sizeof new);
  __ESBMC_assert(new != old, "q is not at the freed address");
  free(q);
  return 0;
}
