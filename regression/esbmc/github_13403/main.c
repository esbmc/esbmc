#include <stdint.h>
#include <stdlib.h>

_Bool nondet_bool(void);
uintptr_t nondet_ulong(void);

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = nondet_ulong();
  __ESBMC_assume(old == (uintptr_t)p);
  char *q = 0;
  if (nondet_bool())
  {
    free(p);
    q = malloc(4);
    if (!q)
      return 0;
    *q = 2;
  }
  char *r = (char *)old;
  if (!q)
    __ESBMC_assert(r == p, "p is live");
  return 0;
}
