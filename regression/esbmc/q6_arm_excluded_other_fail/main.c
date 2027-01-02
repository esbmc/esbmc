#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  int c = __VERIFIER_nondet_int();
  int *p = 0;
  if ((i <= 1 && i != 1 && c) || i == 1)
    p = (int *)((uintptr_t)a + 128 * i);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i can be 1 in the second arm");
  return 0;
}
