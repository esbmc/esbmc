/* Included again by a program that included <cmath> first, so the guard covers
 * the two parts one by one. */
#ifndef OM_C_MATH_H
#define OM_C_MATH_H

#include "definitions.h"

/* Support LLVM's libc++, which defines the float and long double overloads
 * in the top-level :: namespace in <math.h> when __cplusplus is set. These
 * clash with our definitions due to the exception declaration. */
#pragma push_macro("__cplusplus")
#undef __cplusplus
extern "C"
{
#include_next <math.h>
}
#pragma pop_macro("__cplusplus") // restore macro

#endif

/* [depr.c.headers]: the C++ header also declares the overloads of std at global
 * scope, or abs(-0.5) is abs(int). <cmath> undefines the macros among them. */
#if !defined(OM_IN_CMATH) && !defined(OM_MATH_H)
#define OM_MATH_H

#include <cmath>

using std::abs;
using std::acos;
using std::asin;
using std::atan;
using std::atan2;
using std::ceil;
using std::cos;
using std::cosh;
using std::exp;
using std::fabs;
using std::floor;
using std::fmod;
using std::frexp;
using std::ldexp;
using std::log;
using std::log10;
using std::modf;
using std::pow;
using std::sin;
using std::sinh;
using std::sqrt;
using std::tan;
using std::tanh;

using std::fpclassify;
using std::isfinite;
using std::isgreater;
using std::isgreaterequal;
using std::isinf;
using std::isless;
using std::islessequal;
using std::islessgreater;
using std::isnan;
using std::isnormal;
using std::isunordered;
using std::signbit;

#if __cplusplus >= 201103L
using std::acosh;
using std::asinh;
using std::atanh;
using std::cbrt;
using std::copysign;
using std::erf;
using std::erfc;
using std::exp2;
using std::expm1;
using std::fdim;
using std::fma;
using std::fmax;
using std::fmin;
using std::hypot;
using std::ilogb;
using std::lgamma;
using std::llrint;
using std::llround;
using std::log1p;
using std::log2;
using std::logb;
using std::lrint;
using std::lround;
using std::nearbyint;
using std::nextafter;
using std::nexttoward;
using std::remainder;
using std::remquo;
using std::rint;
using std::round;
using std::scalbln;
using std::scalbn;
using std::tgamma;
using std::trunc;
#endif

#endif
