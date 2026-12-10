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
  int *p = (int *)((uintptr_t)&g.a[3] - 4 * (i % 4));
  __ESBMC_assert(*p != 1, "a[0] can be picked");
  return 0;
}
