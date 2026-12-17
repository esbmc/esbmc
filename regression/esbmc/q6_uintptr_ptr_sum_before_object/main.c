#include <stdint.h>
int g[8];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = (int *)((uintptr_t)(g - 2) + 4 * (i % 2));
  __ESBMC_assert(!__ESBMC_same_object(p, g), "before g is not g");
  return 0;
}
