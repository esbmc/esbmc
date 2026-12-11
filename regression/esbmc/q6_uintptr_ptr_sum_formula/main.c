#include <stdint.h>
int g[8], h[8];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = (int *)((uintptr_t)(g + 4) + 4 * (i % 3));
  int *q = (int *)(uintptr_t)(h + 2);
  __ESBMC_assert(
    !__ESBMC_same_object(p, h) && !__ESBMC_same_object(q, g), "own objects");
  return 0;
}
