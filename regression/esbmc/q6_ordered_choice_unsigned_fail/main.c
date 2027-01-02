#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  unsigned code = i < 1 ? 5 : -1;
  if (i <= 1 && code > 1)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "-1 is large here");
  return 0;
}
