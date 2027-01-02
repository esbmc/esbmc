#include <fenv.h>
#include <float.h>
extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  double y = __VERIFIER_nondet_double();
  fesetround(FE_UPWARD);
  __ESBMC_assume(-1.75e308 < x && x < -1.7e308);
  __ESBMC_assume(-1.75e308 < y && y < -1.7e308);
  double s = x + y;
  __ESBMC_assert(s < -DBL_MAX, "a sum past -DBL_MAX rounds up to it");
  return 0;
}
