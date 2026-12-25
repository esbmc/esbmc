#include <stdint.h>
int g[8], h[4];
int main(void)
{
  for (int k = 0; k < 8; k++)
    g[k] = k;
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  int s = 3, n = 0;
  switch (i)
  {
  case 1:
    n = 1; /* fall through */
  case 3:
  case 5:
    s = *(int *)(base + 4 * i);
    *(int *)(base + 4 * i) = 9;
    break;
  default:
    break;
  }
  __ESBMC_assert(s == 3 || s == 5 || (s == 1 && n == 1), "g[1], g[3] or g[5]");
  __ESBMC_assert(g[2] == 2 && g[4] == 4 && g[6] == 6, "other elements");
  __ESBMC_assert(h[0] == 0 && h[3] == 0, "h untouched");
  return 0;
}
