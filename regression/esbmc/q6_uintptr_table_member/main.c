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
  tab[0] = (uintptr_t)&g.b;
  tab[1] = (uintptr_t)&arr[2];
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  __ESBMC_assert(
    p == (n == 0 ? &g.b : &arr[2]), "a member or element address survives");
  return 0;
}
