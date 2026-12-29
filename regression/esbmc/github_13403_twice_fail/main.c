#include <stdint.h>
#include <stdlib.h>

uintptr_t nondet_ulong(void);

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = nondet_ulong();
  __ESBMC_assume(old == (uintptr_t)p);
  char *s = (char *)old;
  if (s != p)
    return 0;
  free(p);
  char *q = malloc(4);
  if (!q)
    return 0;
  uintptr_t now = nondet_ulong();
  __ESBMC_assume(now == (uintptr_t)q);
  char *r = (char *)now;
  if (r != q)
    return 0;
  __ESBMC_assert(now != old, "no reuse");
  free(q);
  return 0;
}
