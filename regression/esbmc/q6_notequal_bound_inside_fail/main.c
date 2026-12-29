#include <stdint.h>
int a[4];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (i <= 40 && i != 4)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 40, and a+4*i inside b");
  return 0;
}
