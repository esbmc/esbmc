#include <stdint.h>
int x = 1, y = 2, z = 3;
int main(void)
{
  int *ptrs[2] = {&x, &y};
  unsigned tab[2] = {1, 0};
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = (uintptr_t)ptrs[tab[n]];
  tab[0] = 0;
  tab[1] = 0;
  ptrs[0] = &z;
  ptrs[1] = &z;
  int *q = (int *)a;
  __ESBMC_assert(*q != (n == 0 ? 2 : 1), "the integer keeps the old element");
  return 0;
}
