#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  if (__VERIFIER_nondet_int())
    __ESBMC_assume(i < 8);
  *(int *)(base + 4 * i) = 1;
  __ESBMC_assert(g[0] <= 1, "store");
  return 0;
}
