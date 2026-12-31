#include <stdint.h>
int a[16], b[64];
int main(void)
{
  int k = __VERIFIER_nondet_int();
  unsigned int i = __VERIFIER_nondet_uint();
  _Bool chosen = k ? i < 4 : i < 64;
  int *p = 0;
  if (chosen)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i is past a when k is 0");
  return 0;
}
