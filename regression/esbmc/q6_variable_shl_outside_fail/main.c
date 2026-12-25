#include <stdint.h>
int g[16], h[64];
int main(void)
{
  unsigned int n = __VERIFIER_nondet_uint();
  __ESBMC_assume(n <= 5);
  int *p = (int *)((uintptr_t)g + 4 * (1u << n));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "1 << 5 is past g, and can be in h");
  return 0;
}
