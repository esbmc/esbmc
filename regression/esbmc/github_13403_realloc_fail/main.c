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
  p = realloc(p, 8);
  if (!p)
    return 0;
  uintptr_t now = nondet_ulong();
  __ESBMC_assume(now == (uintptr_t)p);
  char *r = (char *)now;
  if (r != p)
    return 0;
  __ESBMC_assert(now != old, "moved");
  free(p);
  return 0;
}
