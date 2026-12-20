#include <stdint.h>
int g[4];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  int *p = (int *)((uintptr_t)&g[4] - 4 * (1 + i % 4));
  __ESBMC_assert(*p != 1, "g[0] can be picked");
  return 0;
}
