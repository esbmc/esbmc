#include <stdint.h>
int g[8], h[4];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int m = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && ((n <= 3 && i < n) || (m <= 6 && i < m)))
    *(int *)(base + 4 * i) = 9;
  __ESBMC_assert(g[6] == 0 && g[7] == 0, "the wider arm stops at 5");
  __ESBMC_assert(h[0] == 0 && h[3] == 0, "h untouched");
  return 0;
}
