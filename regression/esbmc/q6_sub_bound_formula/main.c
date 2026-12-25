#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i >= 1 && i <= 8)
    *(int *)(base + 4 * (i - 1)) = 1;
  unsigned int j = __VERIFIER_nondet_uint();
  if (j < 8)
    *(int *)(base + 4 * (7 - j)) = 2;
  __ESBMC_assert(g[0] <= 2, "last store");
  return 0;
}
