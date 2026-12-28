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
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int s = 0;
  if (n <= 5 && j < n && i >= 0 && i < j)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  unsigned m = __VERIFIER_nondet_uint();
  unsigned l = __VERIFIER_nondet_uint();
  unsigned k = __VERIFIER_nondet_uint();
  __ESBMC_assume(m < 4 && m >= l && k <= l);
  *(int *)(base + 4 * k) = 7;
  __ESBMC_assert(h[0] == 100 && g[k] == 7, "h untouched");
  return 0;
}
