#include <stdint.h>
int g[8], h[8];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = (int *)((uintptr_t)&g[8] - 4 * (i % 8 + 1));
  int *q = (int *)((uintptr_t)&h[8] - (4 + (i & 12)));
  __ESBMC_assert(
    !__ESBMC_same_object(p, h) && !__ESBMC_same_object(q, g), "own objects");
  return 0;
}
