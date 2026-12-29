#include <fenv.h>
#include <float.h>
#include <math.h>

extern int __VERIFIER_nondet_int(void);
extern double __VERIFIER_nondet_double(void);

int main(void)
{
  int m = __VERIFIER_nondet_int();
  __ESBMC_assume(
    m == FE_TONEAREST || m == FE_TOWARDZERO || m == FE_UPWARD ||
    m == FE_DOWNWARD);
  fesetround(m);
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > 1e308 && x < 1.5e308);
  double big = x * 10;
  double inf = x * INFINITY;
  double nan = inf - inf;
  double third = 1.0 / 3.0;
  double nz = -0.0 * 2.0;
  float narrow = (float)x;

  __ESBMC_assert(big == INFINITY || big == DBL_MAX, "overflow saturates");
  __ESBMC_assert(nan != nan, "inf - inf is NaN");
  __ESBMC_assert(third > 0.33333 && third < 0.33334, "1 / 3 is near 1/3");
  __ESBMC_assert(signbit(nz), "-0.0 * 2 is -0.0");
  __ESBMC_assert(narrow == INFINITY || narrow == FLT_MAX, "narrowing saturates");
  return 0;
}
