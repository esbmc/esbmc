#include <math.h>

double exp2(double x)
{
__ESBMC_HIDE:;
  /* A whole exponent gives a power of two, which exp() would round. */
  if (fabs(x) < 1100 && x == trunc(x))
    return ldexp(1.0, (int)x);
  return exp(x * M_LN2);
}
