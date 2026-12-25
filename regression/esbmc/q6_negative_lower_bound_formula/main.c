#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i >= -1 && i < 8 && i != -1)
    *(int *)(base + 4 * i) = 1;
  int j = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  if (j >= -1 && n > j && n < 8)
    *(int *)(base + 4 * n) = 2;
  int k = __VERIFIER_nondet_int();
  if ((k == -1 || k == 3) && k != -1)
    *(int *)(base + 4 * k) = 3;
  int m = __VERIFIER_nondet_int();
  if (m >= -1 && (unsigned)m < 8)
    *(int *)(base + 4 * m) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
