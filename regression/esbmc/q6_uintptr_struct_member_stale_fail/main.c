#include <stdint.h>
int arr[4];
struct S
{
  uintptr_t a;
  int pad;
};
struct S tab[2];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint() % 4u;
  tab[0].a = (uintptr_t)&arr[0];
  tab[1].a = (uintptr_t)&arr[i];
  i = (i + 1) % 4u;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n].a;
  int *p = (int *)a;
  __ESBMC_assert(n == 0 || p == &arr[i], "the table holds the old i");
  return 0;
}
