#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    unsigned int i = __VERIFIER_nondet_uint();
    uintptr_t base = (uintptr_t)g;
    __ESBMC_assume(i < 8);
    *(int *)(base + (i << 2)) = k;
  }
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
