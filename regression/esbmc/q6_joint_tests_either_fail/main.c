#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int *p = 0;
  int status = i < 1 ? 2 : __VERIFIER_nondet_int() ? 7 : -1;
  if (i <= 1 && (status == 2 || status >= 0))
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1");
  return 0;
}
