#include <stdint.h>
int a[16], b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int inside = i < 16;
  i = __VERIFIER_nondet_uint();
  int *p = 0;
  if (inside)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "the condition was on the old i");
  return 0;
}
