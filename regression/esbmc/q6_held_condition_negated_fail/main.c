#include <stdint.h>
int a[16], b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int inside = i < 16;
  int *p = 0;
  if (inside == 0)
    p = (int *)((uintptr_t)a + 4 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i is past a, and can be in b");
  return 0;
}
