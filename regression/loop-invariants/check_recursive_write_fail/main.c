#include <assert.h>
int g;
void f(int d)
{
  int i = 0;
  if (d == 0)
  {
    g++;
    return;
  }
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && g <= 1);
  while (i < 3)
  {
    f(d - 1);
    i++;
  }
  assert(g <= 1); // g == 3
}
int main(void)
{
  f(1);
  return 0;
}
