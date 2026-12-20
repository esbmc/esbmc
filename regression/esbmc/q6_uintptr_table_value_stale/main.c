#include <stdint.h>
int g0;
int main(void)
{
  uintptr_t x = (uintptr_t)__VERIFIER_nondet_uint();
  uintptr_t old = x;
  uintptr_t tab[2] = {0};
  tab[0] = (uintptr_t)&g0;
  tab[1] = x;
  x = (uintptr_t)__VERIFIER_nondet_uint();
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(
    n == 0 || (uintptr_t)p == old, "the table keeps the value stored");
  return 0;
}
