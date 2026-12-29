#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned j = __VERIFIER_nondet_uint();
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (i >= j && i < 16)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a negative i converts to 2^31 or more");
  return 0;
}
