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
  unsigned int i = __VERIFIER_nondet_uint(), n = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 64 && n > 0 && n <= 4);
  int s = *(int *)(base + 4 * (i % n));
  __ESBMC_assert(s >= 1 && s <= (int)n, "one of the first n values of g");
  *(int *)(base + 4 * (i % n)) = 7;
  __ESBMC_assert(g[i % n] == 7, "the element stored to");
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
