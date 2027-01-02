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
  unsigned int rem = i % 4;
  int r = *(int *)(base + 4 * rem);
  __ESBMC_assert(r == (int)rem + 1, "the element at i % 4");
  if (i < 2)
  {
    unsigned int twice = i * 2;
    int s = *(int *)(base + 4 * twice);
    __ESBMC_assert(s == 1 || s == 3, "an even element");
  }
  if (i < 8)
  {
    unsigned int half = i / 2;
    uintptr_t offset = 4 * half;
    *(int *)(base + offset) = 7;
    __ESBMC_assert(g[half] == 7, "the element at i / 2");
  }
  __ESBMC_assert(h[0] == 100 && h[3] == 100, "h untouched");
  return 0;
}
