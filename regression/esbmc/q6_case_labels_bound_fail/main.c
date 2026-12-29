#include <stdint.h>
int g[8];
int main(void)
{
  for (int k = 0; k < 8; k++)
    g[k] = k;
  uintptr_t base = (uintptr_t)g;
  int i = __VERIFIER_nondet_int();
  int s = 0;
  switch (i)
  {
  case 3:
  case 5:
    s = *(int *)(base + 4 * i);
  }
  __ESBMC_assert(s != 5, "g[5] can be picked");
  return 0;
}
