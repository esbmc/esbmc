#include <stdint.h>
int g0, g1, g2;
int main(void)
{
  uintptr_t a = __VERIFIER_nondet_int() ? (uintptr_t)&g0 : (uintptr_t)&g1;
  int *p = (int *)a;
  *p = 5;
  __ESBMC_assert(g0 == 5, "g1 can be chosen");
  return 0;
}
