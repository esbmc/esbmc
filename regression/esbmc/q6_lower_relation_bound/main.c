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
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (j >= 0 && i >= j && i < 4)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  int m = __VERIFIER_nondet_int();
  int n = __VERIFIER_nondet_int();
  __ESBMC_assume(m >= 0 && m < n && n < 4);
  *(int *)(base + 4 * n) = 7;
  __ESBMC_assert(h[0] == 100 && g[n] == 7, "h untouched");
  return 0;
}
