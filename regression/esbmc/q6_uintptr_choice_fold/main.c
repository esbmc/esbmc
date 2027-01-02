#include <stdint.h>
int g0, g1, g2;
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    uintptr_t a = (uintptr_t)&g0;
    if (__VERIFIER_nondet_int())
      a = (uintptr_t)&g1;
    else if (__VERIFIER_nondet_int())
      a = (uintptr_t)&g2;
    int *p = (int *)a;
    *p = k + 1;
    __ESBMC_assert(p == &g0 || p == &g1 || p == &g2, "one of three");
  }
  __ESBMC_assert(g0 + g1 + g2 <= 4 + 3 + 2, "last stores");
  return 0;
}
