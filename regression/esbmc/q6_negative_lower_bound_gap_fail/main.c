#include <stdint.h>
int a[64];
int b[64];
int main(void)
{
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (i >= -2 && i < 4 && i != -1)
    p = (int *)((uintptr_t)a + 64 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be -2");
  return 0;
}
