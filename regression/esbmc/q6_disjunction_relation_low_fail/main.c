#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int n = __VERIFIER_nondet_int();
  int m = __VERIFIER_nondet_int();
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (n >= 0 && m >= -1 && i < 1 && (i >= n || i >= m))
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be -1, and a-128 inside b");
  return 0;
}
