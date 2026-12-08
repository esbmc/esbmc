#include <stdint.h>
int g0, g1, g2, g3;
int main(void)
{
  uintptr_t tab[4] = {0};
  g0 = 0;
  tab[0] = (uintptr_t)&g0;
  g1 = 1;
  tab[1] = (uintptr_t)&g1;
  g2 = 2;
  tab[2] = (uintptr_t)&g2;
  g3 = 3;
  tab[3] = (uintptr_t)&g3;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 4u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(*p != 2, "the third entry is reachable");
  return 0;
}
