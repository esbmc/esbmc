#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  /* x is +inf: an infinite factor or addend gives an infinite result, and a
     finite product past DBL_MAX overflows to infinity. */
  __ESBMC_assume(x > DBL_MAX);
  __ESBMC_assert(fma(x, 2.0, -1e308) == INFINITY, "inf factor");
  __ESBMC_assert(fma(2.0, 3.0, -x) == -INFINITY, "-inf addend");
  __ESBMC_assert(fma(1e200, 1e200, 1.0) == INFINITY, "overflow");
  return 0;
}
