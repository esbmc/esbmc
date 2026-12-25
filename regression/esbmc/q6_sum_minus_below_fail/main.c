#include <stdint.h>
int h[4], g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 4);
  /* with i == 0 the address is below g and may be in h */
  int s = *(int *)((uintptr_t)g + 4 * i - 4);
  __ESBMC_assert(s != 100, "h can be picked");
  return 0;
}
