#include <stdint.h>
int g[5], h[5];
int main(void)
{
  for (int k = 0; k < 5; k++)
    h[k] = 100;
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i <= 4);
  int s = *(int *)(base + 4 * (i | 3));
  __ESBMC_assert(s != 100, "4 | 3 is 7, which can be in h");
  return 0;
}
