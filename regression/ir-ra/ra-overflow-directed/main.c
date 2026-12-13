#include <fenv.h>
#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);
extern float __VERIFIER_nondet_float(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  float f = __VERIFIER_nondet_float();
  __ESBMC_assume(x > 1e308 && x < 1.5e308);
  __ESBMC_assume(f > 1e38f && f < 2e38f);
  /* IEEE 754 7.4: toward zero, overflow gives the largest finite value. */
  fesetround(FE_TOWARDZERO);
  __ESBMC_assert(x * 10 == DBL_MAX, "double rtz");
  __ESBMC_assert(f * 10.0f == FLT_MAX, "float rtz");
  fesetround(FE_TONEAREST);
  __ESBMC_assert(f * 10.0f == INFINITY, "float rne");
  return 0;
}
