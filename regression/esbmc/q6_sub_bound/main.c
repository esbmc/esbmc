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
  int s = 1;
  if (i >= 1 && i <= 4)
    s = *(int *)(base + 4 * (i - 1));
  __ESBMC_assert(s >= 1 && s <= 4, "a value of g");
  unsigned int j = __VERIFIER_nondet_uint();
  if (j < 4)
  {
    *(int *)(base + 4 * (3 - j)) = 7;
    __ESBMC_assert(g[3 - j] == 7, "the element stored to");
  }
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
