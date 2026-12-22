#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 3);
  uintptr_t base = (uintptr_t)g;
  int *p = (int *)((base + 4 * i) & ~(uintptr_t)7);
  __ESBMC_assert(p == &g[0] || p == &g[2], "g[0] or g[2]");
  *p = 7;
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  int *q = (int *)(~(uintptr_t)15 & (base + 12));
  __ESBMC_assert(q == &g[0], "constant offset");
  return 0;
}
