#include <stdint.h>
int g[256];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned char c = __VERIFIER_nondet_uchar();
  *(int *)(base + 4 * c) = 1;
  *(int *)(base + 4 * (i & 252)) = 2;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
