#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned i = __VERIFIER_nondet_uint();
  if (i == 16 ? 0 : i <= 16)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  if ((j == 16 || j == 17) ? 0 : j <= 17)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  if (k == 0 ? 0 : k <= 16)
    *(int *)(base + 4 * (k - 1)) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  int last = m == 16;
  if (m <= 16 && !last)
    *(int *)(base + 4 * m) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
