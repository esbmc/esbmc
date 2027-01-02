#include <fenv.h>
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
  double p = 9007199254740992.0 + __VERIFIER_nondet_double() * 0.0;
  double third = 1.0 / 3.0;
  double inf = x * INFINITY;
  double nan = inf - inf;
  float narrow = (float)x;

  __ESBMC_assert(x * 10 != INFINITY, "overflow");
  __ESBMC_assert(p + 1.0 != p, "rounding");
  __ESBMC_assert(third * 3.0 == 1.0, "directed rounding");
  __ESBMC_assert(nan == nan, "inf - inf");
  __ESBMC_assert(narrow != INFINITY, "narrowing overflow");
  return 0;
}
