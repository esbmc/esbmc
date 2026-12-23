#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (j >= 0 && i >= j && i < 8)
    *(int *)(base + 4 * i) = 1;
  int m = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  if (m >= 0 && m < n && n < 8)
    *(int *)(base + 4 * n) = 2;
  unsigned char lo = __VERIFIER_nondet_uchar();
  int k = __VERIFIER_nondet_int();
  if (lo <= k && k < 8)
    *(int *)(base + 4 * k) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
