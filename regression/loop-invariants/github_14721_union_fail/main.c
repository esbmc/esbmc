// As github_14721_integer_fail, with the address read from a union.
#include <stdint.h>
int main(void)
{
  unsigned a[20] = {0};
  unsigned long i = 0;
  uintptr_t u = (uintptr_t)a;
  __ESBMC_loop_invariant(i <= 3);
  while (i < 3)
  {
    u += 4;
    i++;
  }
  union
  {
    uintptr_t u;
    unsigned *p;
  } x;
  x.u = u;
  *x.p = 1;
  __ESBMC_assert(a[3] == 0, "the write after the loop");
}
