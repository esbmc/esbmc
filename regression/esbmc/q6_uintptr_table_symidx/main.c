#include <stdint.h>
int arr[4];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint() % 4u;
  uintptr_t tab[2] = {0};
  tab[0] = (uintptr_t)&arr[0];
  tab[1] = (uintptr_t)&arr[i];
  for (int k = 0; k < 4; k++)
  {
    unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
    uintptr_t a = tab[n];
    int *p = (int *)a;
    __ESBMC_assert(p == &arr[0] || p == &arr[i], "element 0 or 1");
  }
  return 0;
}
