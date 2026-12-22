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
  int s = *(int *)(base + 4 * (i >> 30));
  __ESBMC_assert(s >= 1 && s <= 4, "a value of g");
  *(int *)(base + 4 * (i >> 30)) = 7;
  __ESBMC_assert(g[i >> 30] == 7, "the element stored to");
  int j = __VERIFIER_nondet_int();
  __ESBMC_assume(j >= 0 && j < 12);
  *(int *)(base + 4 * (j / 3)) = 8;
  __ESBMC_assert(g[j / 3] == 8, "the element stored to");
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
