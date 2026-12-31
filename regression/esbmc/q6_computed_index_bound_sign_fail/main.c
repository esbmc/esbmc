#include <stdint.h>
int a[16];
int b[64];
int main(void)
{
  int i = __VERIFIER_nondet_int();
  int *p = 0;
  if (i < 15)
  {
    i++;
    p = (int *)((uintptr_t)a + 4 * i);
  }
  __ESBMC_assert(!__ESBMC_same_object(p, b), "a negative i lands before a");
  return 0;
}
