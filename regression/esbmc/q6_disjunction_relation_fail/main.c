#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int n = __VERIFIER_nondet_int();
  int m = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  if (n > 3 || m > 6)
    return 0;
  if (i >= 0 && (i < n || i < m))
    *(int *)(base + 4 * i) = 9;
  __ESBMC_assert(g[5] == 0, "i < m allows 5");
  return 0;
}
