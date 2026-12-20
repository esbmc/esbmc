/* #11808: below FLT_MAX + ulp/2 a double rounds to FLT_MAX, not to
 * infinity. */
#include <assert.h>
#include <float.h>
#include <math.h>
double nondet_double(void);
int main(void)
{
  double d = nondet_double();
  __ESBMC_assume(d > FLT_MAX && d < 0x1.ffffffp127);
  float f = (float)d;
  assert(isinf(f));
}
