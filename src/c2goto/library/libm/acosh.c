#include <math.h>

double acosh(double x)
{
__ESBMC_HIDE:;
  // C23 F.10.2.1: acosh(1) is +0, acosh(+inf) is +inf, and x < 1 is NaN.
  if (x < 1.0)
    return NAN;
  if (isnan(x) || isinf(x))
    return x;
  // The three ranges follow glibc's e_acosh.c: past 2^28 x * x can overflow
  // and sqrt(x * x - 1) is x, and below 2 log1p keeps the precision log loses
  // near 1.
  double t = x - 1.0;
  return x > 0x1p28 ? log(x) + M_LN2
         : x > 2.0  ? log(2.0 * x - 1.0 / (x + sqrt(x * x - 1.0)))
                    : log1p(t + sqrt(2.0 * t + t * t));
}
