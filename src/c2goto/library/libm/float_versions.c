#include <math.h>

/* The functions whose float version has no model of its own: the double result
 * rounded to float. MSVC's <math.h> defines some of these itself. */
#ifndef _MSC_VER
#  define FLOAT_VERSION(name)                                                  \
    float name##f(float x)                                                     \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      return name(x);                                                          \
    }

#  define FLOAT_VERSION2(name)                                                 \
    float name##f(float x, float y)                                            \
    {                                                                          \
    __ESBMC_HIDE:;                                                             \
      return name(x, y);                                                       \
    }

FLOAT_VERSION(acosh)
FLOAT_VERSION(asinh)
FLOAT_VERSION(atan)
FLOAT_VERSION(cosh)
FLOAT_VERSION(log10)
FLOAT_VERSION(log2)
FLOAT_VERSION(sinh)
FLOAT_VERSION(tan)
FLOAT_VERSION2(atan2)
FLOAT_VERSION2(hypot)
FLOAT_VERSION2(pow)

#  undef FLOAT_VERSION
#  undef FLOAT_VERSION2
#endif
