#include <stdint.h>
int g[16], h[64];
int main(void)
{
  int i = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  __ESBMC_assume(i >= 0 && i < 16 && n <= 4 && n != 0);
  int *p = (int *)((uintptr_t)g + 4 * (i / n));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "15 / -1 is before g, and can be in h");
  return 0;
}
