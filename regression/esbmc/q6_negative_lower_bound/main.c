#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  __ESBMC_assume(i >= -1 && i < 4);
  int s = 0;
  if (i != -1)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s == i + 1, "the element found, or the initial zero");
  int j = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  __ESBMC_assume(j >= -1 && n > j && n < 4);
  *(int *)(base + 4 * n) = 7;
  __ESBMC_assert(h[0] == 100 && g[n] == 7, "h untouched");
  return 0;
}
