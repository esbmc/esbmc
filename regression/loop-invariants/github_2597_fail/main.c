#include <assert.h>

int main()
{
  int lo;
  int mid;
  int hi;
  __VERIFIER_assume(mid > 0);
  lo = 0;
  hi = 2 * mid;
  __ESBMC_loop_invariant(hi - lo == 2 * mid && mid >= 0);
  while (mid > 0)
  {
    lo = lo + 1;
    hi = hi - 1;
    mid = mid - 1;
  }
  assert(lo == hi + 1);
}
