#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    unsigned int i = __VERIFIER_nondet_uint();
    unsigned int j = i < 8 ? i : 0;
    uintptr_t base = (uintptr_t)g;
    *(int *)(base + 4 * j) = k;
  }
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
