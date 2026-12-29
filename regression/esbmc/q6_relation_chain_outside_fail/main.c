#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int n = __VERIFIER_nondet_int();
  int j = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (n <= 2 && j < n && i >= 0 && i <= j)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1, and a+128 inside b");
  return 0;
}
