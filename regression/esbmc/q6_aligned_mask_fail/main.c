#include <stdint.h>
int g[4], h[4];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 3);
  uintptr_t base = (uintptr_t)g;
  int *p = (int *)((base + 4 * i) & ~(uintptr_t)7);
  __ESBMC_assert(p == &g[0], "i == 2 reaches g[2]");
  return 0;
}
