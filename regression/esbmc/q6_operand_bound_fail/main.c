#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 8; k++)
    g[k] = k;
  unsigned int n = __VERIFIER_nondet_uint();
  int s = 0;
  if (n < 3)
    s = *(int *)((uintptr_t)g + 4 * (1u << n));
  __ESBMC_assert(s != 4, "g[4] can be picked");
  return 0;
}
