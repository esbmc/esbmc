#include <stdint.h>
int b[64];
int a[16];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = (int *)((uintptr_t)&a[32] - 4 * (1 + i % 4));
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a+64-124 can be inside b");
  return 0;
}
