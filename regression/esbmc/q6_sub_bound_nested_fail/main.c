#include <stdint.h>
int g[6], h[6];
int main(void)
{
  for (int k = 0; k < 6; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  int j = __VERIFIER_nondet_int();
  __ESBMC_assume(i >= 3 && i <= 6 && j >= 0 && j <= 3);
  int s = *(int *)(base + 4 * (i - j - 1));
  __ESBMC_assert(s != 100, "h can be picked");
  return 0;
}
