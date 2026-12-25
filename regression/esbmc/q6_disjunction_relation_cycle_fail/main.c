#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if ((i < n || i == n) && (n < i || n == i))
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i == n bounds neither");
  return 0;
}
