#include <stdint.h>
int g[256];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  int j = __VERIFIER_nondet_int();
  __ESBMC_assume(j >= 0 && j < 512);
  *(int *)(base + 4 * (i >> 24)) = 1;
  *(int *)(base + 4 * (i / 16777216)) = 2;
  *(int *)(base + 4 * (j >> 1)) = 3;
  *(int *)(base + 4 * (j / 2)) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
