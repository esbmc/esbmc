#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (j >= 1 && i >= j && i <= 3)
    p = (int *)((uintptr_t)(a + 28) - 32 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1, and a+20 inside b");
  return 0;
}
