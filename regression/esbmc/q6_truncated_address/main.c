#include <stdint.h>
int main()
{
  static char x[8];
  char *t = (char *)(uintptr_t)(unsigned long long)(uintptr_t)&x[1];
  __ESBMC_assert(t - x == 1, "the cast keeps every address bit");
  return 0;
}
