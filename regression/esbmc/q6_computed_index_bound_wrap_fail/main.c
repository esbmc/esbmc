#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  unsigned int i = __VERIFIER_nondet_uint();
  unsigned int j = i + 25;
  int *p = 0;
  if (j <= 40)
    p = (int *)((uintptr_t)&a[40] - 4 * j);
  __ESBMC_assert(!__ESBMC_same_object(p, b), "i + 25 can wrap below 25, which lands past a");
  return 0;
}
