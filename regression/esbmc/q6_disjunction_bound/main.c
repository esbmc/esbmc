#include <stdint.h>
int g[8], h[4];
int main(void)
{
  for (int k = 0; k < 8; k++)
    g[k] = k;
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  int s = 3;
  if (i == 3 || i == 5)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s == 3 || s == 5, "g[3] or g[5]");
  if ((i >= 0 && i < 2) || i == 7)
    *(int *)(base + 4 * i) = 9;
  __ESBMC_assert(g[2] == 2 && g[6] == 6, "elements between the arms");
  __ESBMC_assert(h[0] == 0 && h[3] == 0, "h untouched");
  return 0;
}
