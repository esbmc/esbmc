#include <stdint.h>
#include <stdlib.h>

union u
{
  char *p;
  uintptr_t n;
};

uintptr_t nondet_uintptr(void);

int main(void)
{
  char *p = malloc(4);
  if (!p)
    return 0;
  uintptr_t old = nondet_uintptr();
  __ESBMC_assume(old == (uintptr_t)p);
  free(p);
  char *q = malloc(4);
  if (!q)
    return 0;
  union u b;
  b.p = q;
  __ESBMC_assert(b.n != old, "q is not at the freed address");
  free(q);
  return 0;
}
