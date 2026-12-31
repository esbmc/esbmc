#include <math.h>

double sinh(double x)
{
__ESBMC_HIDE:;
  if (x == 0.0)
    return x;
  /* exp(|x|) overflows before half of it does. */
  const double ax = fabs(x);
  if (ax > 709.0)
  {
    const double half = exp(ax * 0.5);
    return (x < 0.0 ? -half : half) * 0.5 * half;
  }
  return (exp(x) - exp(-x)) * 0.5;
}
