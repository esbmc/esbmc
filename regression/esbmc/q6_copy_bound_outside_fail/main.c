#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = i;
  __ESBMC_assume(i < 8);
  int s = *(int *)(base + 4 * j);
  __ESBMC_assert(s != 100, "h[0] can be picked");
  return 0;
}
