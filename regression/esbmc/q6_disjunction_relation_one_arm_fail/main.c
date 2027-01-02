#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int n = __VERIFIER_nondet_uint();
  unsigned int j = __VERIFIER_nondet_uint();
  unsigned int i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (n <= 1 && (i < n || j < n))
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "j < n leaves i unbounded");
  return 0;
}
