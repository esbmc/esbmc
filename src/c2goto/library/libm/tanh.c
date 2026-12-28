#include <math.h>

double tanh(double x)
{
__ESBMC_HIDE:;
  if (x == 0.0)
    return x;
  /* expm1 keeps a small argument's digits; past 22 the result rounds to 1. */
  const double ax = fabs(x);
  const double t = ax > 22.0 ? HUGE_VAL : expm1(2.0 * ax);
  const double r = ax > 0.5 ? 1.0 - 2.0 / (t + 2.0) : t / (t + 2.0);
  return x < 0.0 ? -r : r;
}
