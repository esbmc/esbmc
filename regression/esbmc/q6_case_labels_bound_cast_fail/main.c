#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned i = __VERIFIER_nondet_uint();
  int *p = __VERIFIER_nondet_int() ? &g[1] : &g[2];
  if (i == 3)
    goto read;
  if ((int *)(base + 4 * (uintptr_t)i) == p)
    goto read;
  return 0;
read:;
  int s = *(int *)(base + 4 * (uintptr_t)i);
  __ESBMC_assert(i != 2, "g[2] can be picked");
  return 0;
}
