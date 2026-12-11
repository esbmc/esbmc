/* #11807: below 2^53 the rounding error of x + 1.0 is under 1, so the sum
 * never rounds back to x. */
#include <assert.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 1.0 && x < 1e15);
  assert(x + 1.0 != x);
}
