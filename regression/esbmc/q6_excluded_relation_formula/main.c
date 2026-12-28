#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (n <= 17 && n != 17 && i >= 0 && i < n)
    *(int *)(base + 4 * i) = 1;
  int m = __VERIFIER_nondet_int();
  int j = __VERIFIER_nondet_int();
  if (m >= -1 && m != -1 && j >= m && j < 16)
    *(int *)(base + 4 * j) = 2;
  unsigned o = __VERIFIER_nondet_uint();
  unsigned k = __VERIFIER_nondet_uint();
  if ((o <= 17 && o != 17 && k < o) || k == 3)
    *(int *)(base + 4 * k) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
