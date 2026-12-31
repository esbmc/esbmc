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
  if (i >= 0 && i < 3)
  {
    i++;
    int s = *(int *)(base + 4 * i);
    __ESBMC_assert(s >= 2 && s <= 4, "a value of g past the first");
  }
  unsigned int m = __VERIFIER_nondet_uint();
  unsigned int j = m & 3;
  *(int *)(base + 4 * j) = 7;
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
