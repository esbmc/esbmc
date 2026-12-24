#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i == 3 || i == 5 || (i >= 8 && i < 12))
    *(int *)(base + 4 * i) = 1;
  unsigned int j = __VERIFIER_nondet_uint();
  if (j != 2 && j >= 4)
    return 0;
  *(int *)(base + 4 * j) = 2;
  __ESBMC_assert(g[0] <= 2, "last store");
  return 0;
}
