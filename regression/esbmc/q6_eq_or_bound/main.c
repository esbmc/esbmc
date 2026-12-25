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
  int s = 4;
  if (i == 3)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s == 4, "g[3]");
  unsigned int j = __VERIFIER_nondet_uint();
  if (j < 4)
  {
    s = *(int *)(base + 4 * (j | 2));
    __ESBMC_assert(s == 3 || s == 4, "g[2] or g[3]");
    *(int *)(base + 4 * (j ^ 1)) = 7;
    __ESBMC_assert(g[j ^ 1] == 7, "the element stored to");
  }
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
