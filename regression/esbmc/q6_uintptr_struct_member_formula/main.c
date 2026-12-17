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
  for (int k = 0; k < 4; k++)
  {
    unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
    uintptr_t a = tab[n].a;
    int *p = (int *)a;
    __ESBMC_assert(p == &arr[0] || p == &arr[i], "element 0 or 1");
  }
  return 0;
}
