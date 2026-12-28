#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 8; k++)
    g[k] = k;
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i >= 1 && i <= 8);
  int s = *(int *)((uintptr_t)g + 4 * i - 4);
  __ESBMC_assert(s != 7, "g[7] can be picked");
  return 0;
}
