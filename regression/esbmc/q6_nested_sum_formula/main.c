#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 4 && j < 4);
  *(int *)(base + 4 * i + 16) = 1;
  *(int *)(16 + (4 * i + base)) = 2;
  *(int *)(base + 16 * i + 4 * j) = 3;
  *(int *)((base + 4 * i + 7) & ~(uintptr_t)7) = 4;
  __ESBMC_assert(g[4] <= 4, "last store");
  return 0;
}
