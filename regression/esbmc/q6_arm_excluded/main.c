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
  int s = 0;
  if (i >= 0 && ((i <= 4 && i != 4) || i == 2))
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  unsigned j = __VERIFIER_nondet_uint();
  __ESBMC_assume((j != 0 && j <= 4) || j == 3);
  *(int *)(base + 4 * (j - 1)) = 7;
  __ESBMC_assert(h[0] == 100 && g[j - 1] == 7, "h untouched");
  return 0;
}
