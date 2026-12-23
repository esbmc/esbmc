#include <math.h>

// Python wrappers
double __ESBMC_sin(double x)
{
__ESBMC_HIDE:;
  return sin(x);
}

double __ESBMC_cos(double x)
{
__ESBMC_HIDE:;
  return cos(x);
}

double __ESBMC_sqrt(double x)
{
__ESBMC_HIDE:;
  return sqrt(x);
}

double __ESBMC_exp(double x)
{
__ESBMC_HIDE:;
  return exp(x);
}

double __ESBMC_log(double x)
{
__ESBMC_HIDE:;
  __ESBMC_assert(x > 0.0, "math domain error");

  if (x == 1.0)
    return 0.0;
  return log(x);
}

double __ESBMC_acos(double x)
{
__ESBMC_HIDE:;
  return acos(x);
}

double __ESBMC_atan(double x)
{
__ESBMC_HIDE:;
  return atan(x);
}

double __ESBMC_atan2(double y, double x)
{
__ESBMC_HIDE:;
  return atan2(y, x);
}

double __ESBMC_log2(double x)
{
__ESBMC_HIDE:;
  __ESBMC_assert(x > 0.0, "math domain error");
  return log2(x);
}

double __ESBMC_pow(double x, double y)
{
__ESBMC_HIDE:;
  return pow(x, y);
}

double __ESBMC_fabs(double x)
{
__ESBMC_HIDE:;
  return fabs(x);
}

double __ESBMC_trunc(double x)
{
__ESBMC_HIDE:;
  return trunc(x);
}

double __ESBMC_fmod(double x, double y)
{
__ESBMC_HIDE:;
  return fmod(x, y);
}

// CPython's _float_div_mod (Objects/floatobject.c) for a nonzero y: x % y and
// x // y. fmod is exact; x - floor(x / y) * y rounds.
double __ESBMC_float_mod(double x, double y)
{
__ESBMC_HIDE:;
  double mod = fmod(x, y);
  if (mod == 0.0)
    return copysign(0.0, y);
  if ((y < 0.0) != (mod < 0.0))
    mod += y;
  return mod;
}

double __ESBMC_float_floordiv(double x, double y)
{
__ESBMC_HIDE:;
  double mod = fmod(x, y);
  double div = (x - mod) / y;
  if (mod != 0.0 && (y < 0.0) != (mod < 0.0))
    div -= 1.0;
  if (div == 0.0)
    return (signbit(x) != 0) != (signbit(y) != 0) ? -0.0 : 0.0;
  double floored = floor(div);
  if (div - floored > 0.5)
    floored += 1.0;
  return floored;
}

double __ESBMC_copysign(double x, double y)
{
__ESBMC_HIDE:;
  return copysign(x, y);
}

double __ESBMC_tan(double x)
{
__ESBMC_HIDE:;
  /* Python math.tan wrapper */
  return tan(x);
}

double __ESBMC_asin(double x)
{
__ESBMC_HIDE:;
  /* Python math.asin wrapper */
  return asin(x);
}

double __ESBMC_sinh(double x)
{
__ESBMC_HIDE:;
  /* Python math.sinh wrapper */
  return sinh(x);
}

double __ESBMC_cosh(double x)
{
__ESBMC_HIDE:;
  /* Python math.cosh wrapper */
  return cosh(x);
}

double __ESBMC_tanh(double x)
{
__ESBMC_HIDE:;
  /* Python math.tanh wrapper */
  return tanh(x);
}

double __ESBMC_log10(double x)
{
__ESBMC_HIDE:;
  /* Python math.log10 wrapper */
  __ESBMC_assert(x > 0.0, "math domain error");
  return log10(x);
}

double __ESBMC_inf(void)
{
__ESBMC_HIDE:;
  return INFINITY;
}

double __ESBMC_nan(void)
{
__ESBMC_HIDE:;
  return NAN;
}

double __ESBMC_expm1(double x)
{
__ESBMC_HIDE:;
  return expm1(x);
}

double __ESBMC_log1p(double x)
{
__ESBMC_HIDE:;
  __ESBMC_assert(x > -1.0, "math domain error");
  return log1p(x);
}

double __ESBMC_exp2(double x)
{
__ESBMC_HIDE:;
  return exp2(x);
}

double __ESBMC_asinh(double x)
{
__ESBMC_HIDE:;
  return asinh(x);
}

double __ESBMC_acosh(double x)
{
__ESBMC_HIDE:;
  __ESBMC_assert(x >= 1.0, "math domain error");
  return acosh(x);
}

double __ESBMC_atanh(double x)
{
__ESBMC_HIDE:;
  __ESBMC_assert(x > -1.0 && x < 1.0, "math domain error");
  return atanh(x);
}

double __ESBMC_hypot(double x, double y)
{
__ESBMC_HIDE:;
  return hypot(x, y);
}
