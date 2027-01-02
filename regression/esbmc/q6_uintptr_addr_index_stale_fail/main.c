#include <stdint.h>
unsigned nondet_uint();
int g[4];
int main(void)
{
  unsigned i = nondet_uint();
  if (i < 4)
  {
    unsigned j = i;
    uintptr_t a = (uintptr_t)&g[i];
    i = 0;
    int *q = (int *)a;
    __ESBMC_assert(q == &g[0], "index after the store");
  }
  return 0;
}
