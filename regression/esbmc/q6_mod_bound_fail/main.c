#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint(), n = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 64 && n > 0 && n <= 4);
  int s = *(int *)(base + 4 * (i % n));
  __ESBMC_assert(s != 4, "g[3] can be picked");
  return 0;
}
