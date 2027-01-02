#include <stdint.h>
int g[4], h[4];
int main(void)
{
  uintptr_t past = (uintptr_t)(g + 8);
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i >= 6 && i <= 7);
  int *p = (int *)(past - 4 * (i ^ 6));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "6 ^ 6 is 0, and g + 8 can be in h");
  return 0;
}
