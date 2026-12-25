#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned n = __VERIFIER_nondet_uint();
  unsigned j = __VERIFIER_nondet_uint();
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (i <= j && j <= n && n <= i)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "none has a constant bound");
  return 0;
}
