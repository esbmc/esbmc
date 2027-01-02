#include <assert.h>
int main(void)
{
  int x = 0, y = 0, i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && x <= 3 && x <= i);
  do
  {
    if (i >= 3)
      y++;
    else
      x++;
    i++;
  } while (i < 5);
  assert(x <= 3 && x <= i); // x == 3
  return 0;
}
