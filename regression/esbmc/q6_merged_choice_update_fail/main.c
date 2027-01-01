#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  int *p = 0;
  int code = -1;
  if (i < 1)
    code = 5;
  if (c)
    code = 5;
  if (i <= 1 && code == 5)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1");
  return 0;
}
