#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  int *p = 0;
  int s = i < 1 ? 2 : c ? 7 : -1;
  int t = i < 1 ? 2 : c ? -1 : 7;
  if (i <= 1 && s >= 0 && t <= 3)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1");
  return 0;
}
