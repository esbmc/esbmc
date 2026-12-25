#include <stdint.h>
int g[8];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  unsigned i = __VERIFIER_nondet_uint();
  int *p = __VERIFIER_nondet_int() ? &g[1] : &g[2];
  int s = 0;
  if ((int *)(base + 4 * (uintptr_t)i) != p)
    return 0;
  s = *(int *)(base + 4 * (uintptr_t)i);
  __ESBMC_assert(i != 2, "g[2] can be picked");
  return 0;
}
