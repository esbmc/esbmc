#include <stdint.h>
int a[4];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (i <= 8 && i != 4)
    p = (int *)((uintptr_t)&a[8] - 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 0, and a+32 inside b");
  return 0;
}
