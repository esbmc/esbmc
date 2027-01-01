#include <stdlib.h>
int g = 0;
void h(void)
{
  __ESBMC_assert(g == 0, "h");
}
int main()
{
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 1);
  while (i < 1)
  {
    atexit(h);
    i++;
  }
  g = 1;
  return 0;
}
