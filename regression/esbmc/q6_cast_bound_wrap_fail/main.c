#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if ((unsigned int)i < 0xfffffff8u && i < 16)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be -9, and a-36 inside b");
  return 0;
}
