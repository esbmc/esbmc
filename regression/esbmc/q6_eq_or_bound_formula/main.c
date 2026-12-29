#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i == 3)
    *(int *)(base + 4 * i) = 1;
  unsigned int j = __VERIFIER_nondet_uint();
  if (j < 16)
  {
    *(int *)(base + 4 * (j | 8)) = 2;
    *(int *)(base + 4 * (j ^ 1)) = 3;
  }
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
