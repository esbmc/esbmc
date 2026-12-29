#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
  {
    g[k] = k + 1;
    h[k] = 100;
  }
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  if (i < 2)
  {
    unsigned int twice = i * 2;
    uintptr_t offset = 4 * twice;
    int s = *(int *)(base + offset);
    __ESBMC_assert(s != 3, "i == 1 reads g[2]");
  }
  return 0;
}
