#include <stdint.h>
#include <stdlib.h>

_Bool nondet_bool(void);
uintptr_t nondet_ulong(void);

int main(void)
{
  char *p = malloc(4), *z = malloc(4);
  if (!p || !z)
    return 0;
  uintptr_t old = nondet_ulong();
  __ESBMC_assume(old == (uintptr_t)p);
  free(p);
  // Allocates only where the pointer is NULL.
  char *q = realloc(nondet_bool() ? z : 0, 0);
  if (!q)
    return 0;
  uintptr_t now = nondet_ulong();
  __ESBMC_assume(now == (uintptr_t)q);
  char *r = (char *)now;
  if (r != q)
    return 0;
  __ESBMC_assert(now != old, "no reuse");
  free(q);
  free(z);
  return 0;
}
