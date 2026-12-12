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
  int s = 0;
  if (i < 4)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  int n = __VERIFIER_nondet_int();
  if (n >= 0 && n <= 3)
  {
    int *p = (int *)(base + 4 * n);
    *p = 7;
    __ESBMC_assert(h[0] == 100 && g[n] == 7, "h untouched");
  }
  return 0;
}
