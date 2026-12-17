#include <stdint.h>
int g[4];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  uintptr_t a = (uintptr_t)g + (i & 8);
  a = a + 0;
  int *q = (int *)(a | 0);
  *q = 1;
  __ESBMC_assert(q == &g[0] || q == &g[2], "g[0] or g[2]");
  return 0;
}
