#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (n <= 8 && j < n && i >= 0 && i < j)
    *(int *)(base + 4 * i) = 1;
  unsigned m = __VERIFIER_nondet_uint();
  unsigned l = __VERIFIER_nondet_uint();
  unsigned k = __VERIFIER_nondet_uint();
  unsigned o = __VERIFIER_nondet_uint();
  if (m < 8 && m >= l && k <= l && o <= k)
    *(int *)(base + 4 * o) = 2;
  __ESBMC_assert(g[0] <= 2, "last store");
  return 0;
}
