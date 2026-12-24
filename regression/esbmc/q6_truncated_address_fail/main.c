#include <stdint.h>
int main()
{
  static char x[8];
  // x may lie above 4 GiB, where the cast to unsigned drops address bits.
  char *t = (char *)(uintptr_t)(unsigned)(uintptr_t)&x[1];
  __ESBMC_assert(t - x == 1, "the cast drops address bits");
  return 0;
}
