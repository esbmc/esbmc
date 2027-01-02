#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && i < 3)
  {
    i++;
    int s = *(int *)(base + 4 * i);
    __ESBMC_assert(s != 4, "g[3] can be picked");
  }
  return 0;
}
