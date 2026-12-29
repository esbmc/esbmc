#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int n = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (n <= 16 && i < (unsigned)n)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a negative n converts to 2^31 or more");
  return 0;
}
