#include <stdint.h>
int g[8], h[8];
int main(void)
{
  for (int k = 0; k < 8; k++)
  {
    g[k] = k;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  int a = __VERIFIER_nondet_int();
  int s = *(int *)(base + 4 * (a > 7));
  __ESBMC_assert(s == (a > 7), "g[0] or g[1]");
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  if (i < 8 && n >= 1 && n < 3)
  {
    __ESBMC_assert(*(int *)(base + 4 * (i >> n)) == i >> n, "i >> n");
    __ESBMC_assert(*(int *)(base + 4 * (1u << n)) == 1u << n, "1 << n");
    __ESBMC_assert(*(int *)(base + 4 * (i / n)) == i / n, "i / n");
  }
  unsigned char c = __VERIFIER_nondet_uchar();
  if (a >= 0 && a < 8 && c < 3)
    __ESBMC_assert(*(int *)(base + 4 * (a >> c)) == a >> c, "a >> c");
  __ESBMC_assert(h[0] == 100 && h[7] == 100, "h untouched");
  return 0;
}
