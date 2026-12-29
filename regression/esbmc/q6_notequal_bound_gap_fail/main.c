#include <stdint.h>
int a[4];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (i <= 5 && i != 5 && i != 1 && i != 2 && i != 3)
    p = (int *)((uintptr_t)a + 8 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 4, and a+8*i inside b");
  return 0;
}
