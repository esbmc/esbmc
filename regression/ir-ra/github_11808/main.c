/* #11808: below FLT_MAX + ulp/2 a double rounds to FLT_MAX, from there on to
 * infinity, and an integer below 2^24 converts exactly. */
#include <assert.h>
#include <float.h>
#include <math.h>
double nondet_double(void);
int nondet_int(void);
int main(void)
{
  double d = nondet_double();
  __ESBMC_assume(d > FLT_MAX && d < 0x1.ffffffp127);
  assert((float)d == FLT_MAX);

  double e = nondet_double();
  __ESBMC_assume(e > 1e39 && e < 1e300);
  assert(isinf((float)e) && (float)e > 0);

  int i = nondet_int();
  __ESBMC_assume(i > -16777216 && i < 16777216);
  double x = i;
  assert((double)(float)x == x);
}
