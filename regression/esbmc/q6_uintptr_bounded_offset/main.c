#include <stdint.h>
struct S
{
  int a[4];
  int b;
};
struct S g;
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  for (int k = 0; k < 4; k++)
    g.a[k] = k + 1;
  g.b = 9;
  int *p = (int *)((uintptr_t)&g + 4 * (i % 4));
  __ESBMC_assert(p == &g.a[i % 4], "element i % 4");
  __ESBMC_assert(*p == (int)(i % 4) + 1, "its value");
  int *q = (int *)((uintptr_t)&g.a[1] + (i & 8));
  __ESBMC_assert(q == &g.a[1] || q == &g.a[3], "a[1] or a[3]");
  *q = 0;
  __ESBMC_assert(g.b == 9, "b untouched");
  int n = __VERIFIER_nondet_int();
  int *r = (int *)((uintptr_t)&g + (4 * ((n & 7) % 3) + 4));
  __ESBMC_assert(r >= &g.a[1] && r <= &g.a[3], "a[1] to a[3]");
  return 0;
}
