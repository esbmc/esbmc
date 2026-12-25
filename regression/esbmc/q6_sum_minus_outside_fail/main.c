#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 4 && j < 3);
  /* with i == 3 the address may be past g and in h */
  int s = *(int *)((uintptr_t)g + 4 * i + 8 - 4 * j);
  __ESBMC_assert(s != 100, "h can be picked");
  return 0;
}
