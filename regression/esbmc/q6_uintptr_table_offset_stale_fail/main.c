#include <stdint.h>
int g[2];
int main(void)
{
  uintptr_t x = (uintptr_t)__VERIFIER_nondet_uint();
  uintptr_t tab[2] = {0};
  tab[0] = (uintptr_t)&g[0];
  tab[1] = x + 8;
  x = (uintptr_t)__VERIFIER_nondet_uint();
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(n == 0 || (uintptr_t)p == x + 8, "the table holds the old x");
  return 0;
}
