#include <stdint.h>
int g[16], h[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 16 && n <= 4);
  int *p = (int *)((uintptr_t)g + 4 * (i / n));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "i / 0 is not bounded by i");
  return 0;
}
