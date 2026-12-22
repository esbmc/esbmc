#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  if (i < sizeof(g) / sizeof(*g))
    *(int *)(base + 4 * i) = 1;
  short j = __VERIFIER_nondet_short();
  if (j >= 0 && j < 8)
    *(int *)(base + 4 * j) = 2;
  unsigned char c = __VERIFIER_nondet_uchar();
  if (c < 8)
    *(int *)(base + 4 * c) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
