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
  int *p = (int *)((uintptr_t)&g.a[3] - 4 * (i % 4));
  __ESBMC_assert(p == &g.a[3 - i % 4], "element 3 - i % 4");
  __ESBMC_assert(*p == 4 - (int)(i % 4), "its value");
  int *q = (int *)((uintptr_t)&g.b - (i & 8));
  __ESBMC_assert(q == &g.b || q == &g.a[2], "b or a[2]");
  *q = 0;
  __ESBMC_assert(g.a[3] == 4, "a[3] untouched");
  return 0;
}
