#include <assert.h>

int main()
{
  int x = 10;
  __ESBMC_loop_invariant(x >= 1 && x <= 10);
  __ESBMC_loop_decreases(x);
  do
    x--;
  while (x > 0);
  assert(x == 0);
  return 0;
}
