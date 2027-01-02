#include <assert.h>
void inc(int *q)
{
  *q = *q + 1;
}
int main(void)
{
  int x = 0, i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && x <= 1);
  while (i < 5)
  {
    inc(&x);
    i++;
  }
  assert(x <= 1); // x == 5
  return 0;
}
