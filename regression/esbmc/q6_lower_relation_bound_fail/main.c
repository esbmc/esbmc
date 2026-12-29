#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (j >= 0 && i >= j && i < 4)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s != 1, "g[0] can be picked");
  return 0;
}
