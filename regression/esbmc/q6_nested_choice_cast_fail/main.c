#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  int *p = 0;
  int code = i < 1 ? 1 : c ? c > 5 : -1;
  if (i <= 1 && code == 1)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1");
  return 0;
}
