#include <stdint.h>
int g[8], h[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    unsigned int i = __VERIFIER_nondet_uint();
    int *p = (int *)((uintptr_t)&g[7] - 4 * (i % 8));
    *p = k;
    int *q = (int *)((uintptr_t)&h[6] - (i & 12));
    *q = k;
  }
  __ESBMC_assert(g[0] <= 3 && h[2] <= 3, "last stores");
  return 0;
}
