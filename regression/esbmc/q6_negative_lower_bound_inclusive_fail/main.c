#include <stdint.h>
int a[64];
int b[64];
int main(void)
{
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (j >= -1 && i >= j && i < 4)
    p = (int *)((uintptr_t)a + 64 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can equal j, -1");
  return 0;
}
