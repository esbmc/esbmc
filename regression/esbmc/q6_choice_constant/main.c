#include <stdint.h>
int g[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    g[k] = k + 1;
  uintptr_t base = (uintptr_t)g;
  unsigned i = __VERIFIER_nondet_uint();
  int code = i < 4 ? 5 : -1;
  int s = 0;
  if (code == 5)
    s = *(int *)(base + 4 * i);
  __ESBMC_assert(s >= 0 && s <= 4, "a value of g or the initial zero");
  return 0;
}
