#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i >= 0 && ((i <= 16 && i != 16) || i == 3))
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  if ((j != 0 && j <= 16) || j == 3)
    *(int *)(base + 4 * (j - 1)) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  if (k <= 16 && ((k != 16 && c) || k == 3))
    *(int *)(base + 4 * k) = 3;
  unsigned m = __VERIFIER_nondet_uint();
  if (m != 16 ? m <= 16 : 0)
    *(int *)(base + 4 * m) = 4;
  __ESBMC_assert(g[0] <= 4, "last store");
  return 0;
}
