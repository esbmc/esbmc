#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (i >= 0 && ((i <= 4 && i != 4) || i == 2))
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s != 4, "g[3] can be picked");
  return 0;
}
