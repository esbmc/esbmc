#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (n ? i == 0 : 2)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a nonzero arm bounds nothing");
  return 0;
}
