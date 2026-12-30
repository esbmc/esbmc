#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int m = __VERIFIER_nondet_uint();
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (m <= 2 && ((n <= 1 && i < n) || (n <= m && i < n)))
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "n can be 2 in the second arm");
  return 0;
}
