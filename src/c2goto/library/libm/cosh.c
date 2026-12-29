#include <math.h>

double cosh(double x)
{
__ESBMC_HIDE:;
  /* exp(|x|) overflows before half of it does. */
  const double ax = fabs(x);
  if (ax > 709.0)
  {
    const double half = exp(ax * 0.5);
    return half * 0.5 * half;
  }
  return (exp(x) + exp(-x)) * 0.5;
}
