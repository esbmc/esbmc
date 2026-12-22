#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    unsigned int i = __VERIFIER_nondet_uint();
    __ESBMC_assume(i < 8);
    *(int *)(((uintptr_t)g + 4 * i) & ~(uintptr_t)15) = k;
  }
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
