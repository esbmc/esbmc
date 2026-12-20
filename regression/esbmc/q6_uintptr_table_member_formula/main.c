#include <stdint.h>
struct s
{
  int a;
  int b;
};
struct s g;
int arr[4];
int main(void)
{
  uintptr_t tab[2] = {0};
  uintptr_t s = 0;
  tab[0] = (uintptr_t)&g.b;
  tab[1] = (uintptr_t)&arr[2];
  for (int k = 0; k < 4; k++)
  {
    unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
    uintptr_t a = tab[n];
    int *p = (int *)a;
    s += (uintptr_t)p;
  }
  __ESBMC_assert(s != 123456789 || __VERIFIER_nondet_int(), "reads");
  return 0;
}
