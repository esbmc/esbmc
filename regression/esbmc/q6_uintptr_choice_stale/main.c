#include <stdint.h>
int g0, g1, g2, g3;
int main(void)
{
  int *q = __VERIFIER_nondet_int() ? &g0 : &g1;
  uintptr_t a = __VERIFIER_nondet_int() ? (uintptr_t)q : (uintptr_t)&g2;
  q = &g3;
  int *p = (int *)a;
  *p = 5;
  __ESBMC_assert(g3 == 0, "q was reassigned after the cast");
  return 0;
}
