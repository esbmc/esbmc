#include <assert.h>
#include <math.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(!(x >= 0.0));
  // x may be a NaN of either sign; anything else is negative.
  assert(isnan(x) || signbit(x));
  return 0;
}
