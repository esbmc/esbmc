#include <stdint.h>
int g0, g1;
int main(void)
{
  int *ptrs[2] = {&g0, &g1};
  g0 = __VERIFIER_nondet_int();
  g1 = __VERIFIER_nondet_int();
  unsigned n = (unsigned)__VERIFIER_nondet_int();
  uintptr_t a = (uintptr_t)ptrs[n & 1u];
  int *p = (int *)a;
  __ESBMC_assert(*p == g0 || *p == g1, "cast back keeps the pointer");
  return 0;
}
