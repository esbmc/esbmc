#include <stdint.h>
int x = 1, y = 2, z = 3;
int main(void)
{
  int *p = __VERIFIER_nondet_int() ? &x : &y;
  uintptr_t a = (uintptr_t)p;
  if (__VERIFIER_nondet_int())
    p = &z;
  int *q = (int *)a;
  __ESBMC_assert(*q == 1 || *q == 2, "old targets");
  return 0;
}
