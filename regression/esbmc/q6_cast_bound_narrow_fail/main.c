#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned long i = __VERIFIER_nondet_ulong();
  int *p = 0;
  if ((unsigned int)i < 16)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a+4*2^32 can be inside b");
  return 0;
}
