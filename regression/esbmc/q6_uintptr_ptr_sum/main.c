#include <stdint.h>
int g[8];
int main(void)
{
  g[5] = 7;
  int *p = (int *)(uintptr_t)(g + 4);
  int *q = (int *)((uintptr_t)(g + 2) + 4 * 3);
  __ESBMC_assert(*q == 7 && q == p + 1, "g+2 plus 3 ints is g[5]");
  return 0;
}
