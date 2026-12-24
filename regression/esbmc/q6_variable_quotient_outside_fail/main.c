#include <stdint.h>
int g[16], h[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  __ESBMC_assume(i <= 40 && n >= 1 && n <= 4);
  int *p = (int *)((uintptr_t)g + 4 * (i / n));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "40 / 1 is past g, and can be in h");
  return 0;
}
