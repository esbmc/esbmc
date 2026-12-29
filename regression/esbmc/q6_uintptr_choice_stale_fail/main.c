#include <stdint.h>
int g0, g1, g2, g3;
int main(void)
{
  int *q = __VERIFIER_nondet_int() ? &g0 : &g1;
  uintptr_t a = __VERIFIER_nondet_int() ? (uintptr_t)q : (uintptr_t)&g2;
  q = &g3;
  int *p = (int *)a;
  *p = 5;
  __ESBMC_assert(g1 == 0, "the old q can be g1");
  return 0;
}
