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
  if (i >= 0 && i < sizeof(g) / sizeof(*g))
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  unsigned char c = __VERIFIER_nondet_uchar();
  if (c <= 3)
  {
    int *p = (int *)(base + 4 * c);
    *p = 7;
    __ESBMC_assert(h[0] == 100 && g[c] == 7, "h untouched");
  }
  return 0;
}
