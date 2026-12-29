#include <stdint.h>
int g[8], h[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    unsigned int i = __VERIFIER_nondet_uint();
    int *p = (int *)((uintptr_t)g + 4 * (i % 8));
    *p = k;
    int *q = (int *)((i & 12) + (uintptr_t)&h[2]);
    *q = k;
    int n = __VERIFIER_nondet_int();
    int *r = (int *)((uintptr_t)g + (4 * ((n & 7) % 3) + 4));
    *r = k;
  }
  __ESBMC_assert(g[0] <= 3 && h[2] <= 3, "last stores");
  return 0;
}
