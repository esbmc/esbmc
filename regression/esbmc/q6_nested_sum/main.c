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
    g[k].value = k + 1;
  for (int k = 0; k < 8; k++)
    h[k] = 100;
  unsigned int i = __VERIFIER_nondet_uint();
  __ESBMC_assume(i < 3);
  uintptr_t base = (uintptr_t)g;
  int s = *(int *)(base + sizeof(struct item) * i + 4);
  __ESBMC_assert(s == (int)i + 1, "the value of g[i]");
  int *t = (int *)(base + 8 * i + (i < 2 ? 4 : 0));
  __ESBMC_assert(*t == (i < 2 ? (int)i + 1 : 0), "g[0].value to g[2].key");
  *(int *)(4 + (sizeof(struct item) * i + base) + 8) = 7;
  __ESBMC_assert(g[i + 1].value == 7, "the value stored to");
  int *p = (int *)((base + 4 * i + 7) & ~(uintptr_t)7);
  __ESBMC_assert(p == &g[(i + 1) / 2].key, "rounded up to an item");
  __ESBMC_assert(h[0] == 100 && h[7] == 100, "h untouched");
  return 0;
}
