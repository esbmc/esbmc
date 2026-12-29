#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  unsigned int j = __VERIFIER_nondet_uint();
  int s = 0;
  if (j < 4)
    s = *(int *)(base + 4 * (j | 2));
  __ESBMC_assert(s != 4, "g[3] can be picked");
  return 0;
}
