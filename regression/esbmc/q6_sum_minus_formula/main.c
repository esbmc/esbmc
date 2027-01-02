#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = __VERIFIER_nondet_uint();
  __ESBMC_assume(i >= 1 && i <= 12 && j < 4);
  *(int *)(base + 4 * i - 4) = 1;
  *(int *)(base - 4 * j + 12) = 2;
  *(int *)((uintptr_t)&g[2] + 4 * j - 8) = 3;
  *(int *)((base + 4 * i - 4) & ~(uintptr_t)7) = 4;
  __ESBMC_assert(g[4] <= 4, "last store");
  return 0;
}
