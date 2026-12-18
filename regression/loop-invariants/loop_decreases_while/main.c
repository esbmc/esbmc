#include <assert.h>

int main()
{
  int n = nondet_int();
  __ESBMC_assume(n >= 0 && n < 100);
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= n);
  __ESBMC_loop_decreases(n - i);
  while (i < n)
    i++;
  assert(i == n);
  return 0;
}
