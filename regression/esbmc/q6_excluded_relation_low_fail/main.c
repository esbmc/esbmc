#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int m = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (m != 1 && i >= m && i <= 1)
    p = (int *)((uintptr_t)&a[32] - 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "m and i can be 0");
  return 0;
}
