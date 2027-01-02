#include <assert.h>
int main(void)
{
  int a = 0, b = 0, i = 0;
  int *p = &a;
  __ESBMC_loop_invariant(0 <= i && i <= 3 && (p == &a || p == &b));
  while (i < 3)
  {
    *p = 7;
    p = &b;
    i++;
  }
  assert(i == 3);
  return 0;
}
