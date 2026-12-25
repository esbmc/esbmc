#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = i & 7;
  *(int *)(base + 4 * j) = 1;
  int k = __VERIFIER_nondet_int();
  if (k >= 0 && k < 7)
  {
    k++;
    *(int *)(base + 4 * k) = 2;
  }
  __ESBMC_assert(g[0] <= 2, "stores");
  return 0;
}
