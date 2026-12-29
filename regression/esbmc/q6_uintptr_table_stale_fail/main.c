#include <stdint.h>
int g0, g1;
int main(void)
{
  uintptr_t tab[2] = {0};
  g0 = 5;
  g1 = 7;
  tab[0] = (uintptr_t)&g0;
  tab[1] = (uintptr_t)&g0;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  tab[0] = (uintptr_t)&g1;
  tab[1] = (uintptr_t)&g1;
  n = 0;
  int *p = (int *)a;
  __ESBMC_assert(*p == 7, "a does not see the table written after it was read");
  return 0;
}
