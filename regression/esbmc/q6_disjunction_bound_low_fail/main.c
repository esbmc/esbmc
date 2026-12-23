#include <stdint.h>
int b[64];
int a[16];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  if (i == 4 || i == 20)
  {
    int *p = (int *)((uintptr_t)&a[32] - 4 * i);
    __ESBMC_assert(!__ESBMC_same_object(p, b), "a+112 can be inside b");
  }
  return 0;
}
