#include <stdint.h>
int g[4];
int h[4];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  int *p = (int *)((uintptr_t)&g[4] - 4 * (1 + i % 4));
  __ESBMC_assert(p == &g[3 - i % 4], "element 3 - i % 4");
  __ESBMC_assert(*p == 4 - (int)(i % 4), "its value");
  __ESBMC_assert(!__ESBMC_same_object(p, h), "not h");
  return 0;
}
