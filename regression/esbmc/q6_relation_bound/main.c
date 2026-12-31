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
  int n = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (n <= 4 && i >= 0 && i < n)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  unsigned m = __VERIFIER_nondet_uint();
  unsigned j = __VERIFIER_nondet_uint();
  __ESBMC_assume(m < 4 && m >= j);
  *(int *)(base + 4 * j) = 7;
  __ESBMC_assert(h[0] == 100 && g[j] == 7, "h untouched");
  return 0;
}
