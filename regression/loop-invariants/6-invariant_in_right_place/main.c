#include <assert.h>

int main()
{
  int i = 0;
  int sum = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 100);
  __ESBMC_loop_invariant(sum == i * 10);
  while (i < 100)
  {
    int j = 0;
    // Inside the outer body, but immediately before the inner loop it
    // describes, so it is used.
    __ESBMC_loop_invariant(j >= 0 && j <= 10);
    while (j < 10)
      j++;
    sum += j;
    i++;
  }
  assert(sum == 1000);
  return 0;
}
