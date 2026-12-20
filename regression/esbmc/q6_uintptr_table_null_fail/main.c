#include <stdint.h>
int g0;
int main(void)
{
  uintptr_t tab[2] = {0};
  tab[0] = (uintptr_t)&g0;
  unsigned n = (unsigned)__VERIFIER_nondet_int() % 2u;
  uintptr_t a = tab[n];
  int *p = (int *)a;
  return *p;
}
