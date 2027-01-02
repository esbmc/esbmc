/* Included again by a program that included <cstdlib> first, so the guard
 * covers only what this header adds to the C library's. */
#include_next <stdlib.h>

/* [depr.c.headers]: the C++ header also declares the overloads of std at global
 * scope, or abs(-0.5) is abs(int). */
#if !defined(OM_IN_CSTDLIB) && !defined(OM_STDLIB_H)
#  define OM_STDLIB_H
#  include <cstdlib>
using std::abs;
#endif
