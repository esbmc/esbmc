#include <math.h>

/* glibc declares these for _GNU_SOURCE only. */
#define sincos_def(type, name)                                                 \
  void name(type x, type *sine, type *cosine)                                  \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    *sine = (type)sin(x);                                                      \
    *cosine = (type)cos(x);                                                    \
  }

sincos_def(float, sincosf);
sincos_def(double, sincos);

/* POSIX: lgamma(x), and the sign of gamma(x), which is negative only for some
 * negative x. Like lgamma, the value is not modelled. */
#define lgamma_r_def(type, name)                                               \
  type name(type x, int *sign)                                                 \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    *sign = x < 0 && nondet_bool() ? -1 : 1;                                   \
    type result;                                                               \
    return result;                                                             \
  }

lgamma_r_def(float, lgammaf_r);
lgamma_r_def(double, lgamma_r);
lgamma_r_def(long double, lgammal_r);
