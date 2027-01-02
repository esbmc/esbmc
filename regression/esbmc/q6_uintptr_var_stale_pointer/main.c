#include <stdint.h>
int nondet_int();
int x = 1, y = 2, z = 3;
int main(void)
{
  int *p = nondet_int() ? &x : &y;
  uintptr_t a = (uintptr_t)p;
  p = &z;
  int *q = (int *)a;
  __ESBMC_assert(*q == 1 || *q == 2, "old targets");
  return 0;
}
