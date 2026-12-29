#include <stdint.h>

int g[8];

int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 3);
  *(int *)((uintptr_t)g + 8 * i + (i < 2 ? 4 : 16)) = 1;
  return 0;
}
