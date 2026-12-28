#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint(), n = __VERIFIER_nondet_uint();
  if (n > 0 && n <= 16)
    *(int *)(base + 4 * (i % n)) = 1;
  int j = __VERIFIER_nondet_int(), m = __VERIFIER_nondet_int();
  __ESBMC_assume(j >= 0 && m > 0 && m <= 16);
  *(int *)(base + 4 * (j % m)) = 2;
  unsigned int k = __VERIFIER_nondet_uint(), w = __VERIFIER_nondet_uint();
  __ESBMC_assume(k < 16 && w > 0);
  *(int *)(base + 4 * (k % w)) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
