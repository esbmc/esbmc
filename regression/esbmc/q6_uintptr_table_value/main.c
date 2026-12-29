#include <stdint.h>
int g0;
int main(void)
{
  uintptr_t x = (uintptr_t)__VERIFIER_nondet_uint();
  uintptr_t tab[2] = {0};
  g0 = __VERIFIER_nondet_int();
  tab[0] = (uintptr_t)&g0;
  tab[1] = x;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assume(n == 0 || a == x);
  __ESBMC_assert(
    (int *)a == p && (n == 1 || *p == g0), "a table element is its own value");
  return 0;
}
