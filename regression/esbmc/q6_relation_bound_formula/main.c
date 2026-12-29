#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (n <= 8 && i >= 0 && i < n)
    *(int *)(base + 4 * i) = 1;
  unsigned m = __VERIFIER_nondet_uint();
  unsigned j = __VERIFIER_nondet_uint();
  if (m < 8 && m >= j)
    *(int *)(base + 4 * j) = 2;
  unsigned long len = __VERIFIER_nondet_ulong();
  int k = __VERIFIER_nondet_int();
  if (len <= 8 && k < len)
    *(int *)(base + 4 * k) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
