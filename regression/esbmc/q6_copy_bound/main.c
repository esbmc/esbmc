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
  unsigned int j = i;
  __ESBMC_assume(i < 4);
  int s = *(int *)(base + 4 * j);
  __ESBMC_assert(s >= 1 && s <= 4, "a value of g");
  unsigned int m = __VERIFIER_nondet_uint();
  unsigned int n = m;
  if (n < 4)
    *(int *)(base + 4 * m) = 7;
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
