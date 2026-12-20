#include <stdint.h>
int arr[4];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint() % 4u;
  uintptr_t tab[2] = {0};
  tab[0] = (uintptr_t)&arr[0];
  tab[1] = (uintptr_t)&arr[i];
  i = (i + 1) % 4u;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(n == 0 || p == &arr[i], "the table holds the old i");
  return 0;
}
