#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int m = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && ((n <= 16 && i < n) || i == 3))
    *(int *)(base + 4 * i) = 1;
  if (i >= 0 && ((n <= 16 && i < n) || (m <= 8 && i < m)))
    *(int *)(base + 4 * i) = 2;
  if (i < 16 && (i == 3 || (n >= 0 && i >= n)))
    *(int *)(base + 4 * i) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
