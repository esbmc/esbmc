// As github_14721_integer_fail, with the address read from a copy.
#include <stdint.h>
#include <string.h>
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
  unsigned *p;
  memcpy(&p, &u, sizeof p);
  *p = 1;
  __ESBMC_assert(a[3] == 0, "the write after the loop");
}
