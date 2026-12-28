#include <stdint.h>
struct item
{
  int key;
  int value;
} g[4];
int h[8];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k].key = 10 + k;
    g[k].value = 20 + k;
  }
  for (int k = 0; k < 8; k++)
    h[k] = 100;
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = __VERIFIER_nondet_uint();
  __ESBMC_assume(i >= 1 && i <= 4 && j < 3);
  int s = *(int *)(base + sizeof(struct item) * i - 8);
  __ESBMC_assert(s == 9 + (int)i, "key of g[i - 1]");
  s = *(int *)(base - 8 * j + 20);
  __ESBMC_assert(s == 22 - (int)j, "value of g[2 - j]");
  *(int *)((uintptr_t)&g[1].value + 8 * j - 8) = 7;
  __ESBMC_assert(g[j].value == 7, "the value stored to");
  int *p = (int *)((base + 8 * i - 4) & ~(uintptr_t)7);
  __ESBMC_assert(p == &g[i - 1].key, "rounded down to an item");
  __ESBMC_assert(h[0] == 100 && h[7] == 100, "h untouched");
  return 0;
}
