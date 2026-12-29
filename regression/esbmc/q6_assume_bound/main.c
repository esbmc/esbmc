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
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 4);
  int s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 1 && s <= 4, "a value of g");
  int n = __VERIFIER_nondet_int();
  __ESBMC_assume(n >= 0 && n <= 3);
  *(int *)(base + 4 * n) = 7;
  __ESBMC_assert(h[0] == 100 && g[n] == 7, "h untouched");
  return 0;
}
