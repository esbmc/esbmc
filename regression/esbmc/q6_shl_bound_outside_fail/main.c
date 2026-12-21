#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (i < 32)
    p = (int *)((uintptr_t)a + (i << 2));
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a+64 can be inside b");
  return 0;
}
