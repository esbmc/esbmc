#include <complex.h>
#include <math.h>

#ifdef _MSC_VER
#  define COMPLEX_DOUBLE _Dcomplex
#  define CREAL(z) ((z)._Val[0])
#  define CIMAG(z) ((z)._Val[1])
#else
#  define COMPLEX_DOUBLE double complex
#  define CREAL(z) __real__(z)
#  define CIMAG(z) __imag__(z)
#endif

double creal(COMPLEX_DOUBLE z)
{
__ESBMC_HIDE:;
  return CREAL(z);
}

double cimag(COMPLEX_DOUBLE z)
{
__ESBMC_HIDE:;
  return CIMAG(z);
}

double cabs(COMPLEX_DOUBLE z)
{
__ESBMC_HIDE:;
  return hypot(CREAL(z), CIMAG(z));
}

double carg(COMPLEX_DOUBLE z)
{
__ESBMC_HIDE:;
  return atan2(CIMAG(z), CREAL(z));
}

#ifndef _MSC_VER

#  define creal_def(type, real_name, imag_name)                                \
    type real_name(type complex z)                                             \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      return CREAL(z);                                                         \
    }                                                                          \
    type imag_name(type complex z)                                             \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      return CIMAG(z);                                                         \
    }

/* C17 7.3.9.5p2: every infinity, even one with a NaN part, projects to
 * positive infinity on the real axis. */
#  define conj_def(type, conj_name, proj_name, copysign_func)                  \
    type complex conj_name(type complex z)                                     \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      CIMAG(z) = -CIMAG(z);                                                    \
      return z;                                                                \
    }                                                                          \
    type complex proj_name(type complex z)                                     \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      if (isinf(CREAL(z)) || isinf(CIMAG(z)))                                  \
      {                                                                        \
        CREAL(z) = INFINITY;                                                   \
        CIMAG(z) = copysign_func(0, CIMAG(z));                                 \
      }                                                                        \
      return z;                                                                \
    }

creal_def(float, crealf, cimagf);
creal_def(long double, creall, cimagl);
conj_def(double, conj, cproj, copysign);
conj_def(float, conjf, cprojf, copysignf);
conj_def(long double, conjl, cprojl, copysignl);

float cabsf(float complex z)
{
__ESBMC_HIDE:;
  return hypot(CREAL(z), CIMAG(z));
}

float cargf(float complex z)
{
__ESBMC_HIDE:;
  return atan2(CIMAG(z), CREAL(z));
}

#endif
