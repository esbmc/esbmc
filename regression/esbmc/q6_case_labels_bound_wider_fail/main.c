#include <stdint.h>
int g[4], h[4];
int main(void)
{
  for (int k = 0; k < 4; k++)
    h[k] = 100;
  uintptr_t base = (uintptr_t)g;
  unsigned int i = __VERIFIER_nondet_uint();
  int s = 0;
  switch (i)
  {
  case 3:
  case 5:
    s = *(int *)(base + 4 * i);
  }
  __ESBMC_assert(s != 100, "h can be picked");
  return 0;
}
