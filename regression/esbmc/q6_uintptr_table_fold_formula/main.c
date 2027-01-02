#include <stdint.h>
int g0, g1, g2, g3;
int main(void)
{
  uintptr_t tab[4] = {0};
  g0 = __VERIFIER_nondet_int();
  tab[0] = (uintptr_t)&g0;
  g1 = __VERIFIER_nondet_int();
  tab[1] = (uintptr_t)&g1;
  g2 = __VERIFIER_nondet_int();
  tab[2] = (uintptr_t)&g2;
  g3 = __VERIFIER_nondet_int();
  tab[3] = (uintptr_t)&g3;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 4u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(
    *p == g0 || *p == g1 || *p == g2 || *p == g3, "the table read keeps the pointer");
  return 0;
}
