#include <assert.h>
int main(void)
{
  int x = 0, i = 0;
  int *p = &x;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && x <= 1);
  while (i < 5)
  {
    *p = *p + 1;
    i++;
  }
  assert(x <= 1); // x == 5
  return 0;
}
