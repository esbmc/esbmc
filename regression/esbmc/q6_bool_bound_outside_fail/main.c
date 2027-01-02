#include <stdint.h>
int g[1], h[64];
int main(void)
{
  int a = __VERIFIER_nondet_int();
  int *p = (int *)((uintptr_t)g + 4 * (2 * (a > 7)));
  __ESBMC_assert(!__ESBMC_same_object(p, h), "2 is past g, and can be in h");
  return 0;
}
