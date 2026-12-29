#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && i <= 8 && i != 8)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  if (j != 9 && j != 8 && j != 10 && j <= 10)
    *(int *)(base + 4 * j) = 2;
  int k = __VERIFIER_nondet_int();
  if (k >= 0 && k <= 8)
  {
    if (k == 8)
      return 0;
    *(int *)(base + 4 * k) = 3;
  }
  short m = __VERIFIER_nondet_short();
  if (m >= 0 && m <= 8 && 8 != m)
    *(int *)(base + 4 * m) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  if (n <= 8 && n != 0)
    *(int *)((uintptr_t)&g[8] - 4 * n) = 5;
  __ESBMC_assert(g[0] <= 5, "last store");
  return 0;
}
