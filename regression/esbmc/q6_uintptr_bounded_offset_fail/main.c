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
  int *p = (int *)((uintptr_t)&g + 4 * (i % 4));
  __ESBMC_assert(*p != 4, "a[3] can be picked");
  return 0;
}
