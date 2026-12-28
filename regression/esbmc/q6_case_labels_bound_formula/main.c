#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  switch (i)
  {
  case 3:
  case 5:
  case 8 ... 11:
    *(int *)(base + 4 * i) = 1;
  }
  int j = __VERIFIER_nondet_int();
  if (j == 2)
    goto store;
  if (j < 4 || j > 7)
    return 0;
store:
  *(int *)(base + 4 * j) = 2;
  __ESBMC_assert(g[0] <= 2, "last store");
  return 0;
}
