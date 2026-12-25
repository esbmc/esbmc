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
    s = *(int *)(base + (i << 2));
  __ESBMC_assert(s >= 1 && s <= 4, "a value of g or the initial zero");
  if (i < 4)
    *(int *)(base + (i << 2)) = 7;
  __ESBMC_assert(h[0] == 100 && g[i < 4 ? i : 0] <= 7, "h untouched");
  return 0;
}
