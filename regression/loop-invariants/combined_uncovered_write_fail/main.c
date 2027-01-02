#include <assert.h>
int x;
// Recursive, so no summary names what it returns.
int *pick(int n)
{
  return n ? &x : pick(1);
}
int main(void)
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 5 && x <= 1);
  while (i < 5)
  {
    *pick(0) += 1;
    i++;
  }
  assert(x <= 1); // x == 5
  return 0;
}
