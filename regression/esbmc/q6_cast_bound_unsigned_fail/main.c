#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if ((int)i < 16)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 2^32-9, and a+4*i inside b");
  return 0;
}
