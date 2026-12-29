#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i < 0)
    return 0;
  while (i < 7)
  {
    i++;
    *(int *)(base + 4 * i) = 1;
  }
  __ESBMC_assert(g[0] <= 1, "stores");
  return 0;
}
