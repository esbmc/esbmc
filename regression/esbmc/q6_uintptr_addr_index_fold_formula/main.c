#include <stdint.h>
unsigned nondet_uint();
int g[16];
int main(void)
{
  unsigned i = nondet_uint();
  if (i < 16)
  {
    uintptr_t a = (uintptr_t)&g[i];
    int *q = (int *)a;
    __ESBMC_assert(q == &g[i], "same element");
  }
  return 0;
}
