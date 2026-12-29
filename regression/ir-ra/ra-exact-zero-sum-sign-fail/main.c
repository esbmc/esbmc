#include <fenv.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  fesetround(FE_DOWNWARD);
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(isfinite(x) && x != 0.0);
  double y = x, pz = 0.0, nz = -0.0;

  __ESBMC_assert(!signbit(x - y), "x - x");
  __ESBMC_assert(!signbit(x + -y), "x + -x");
  __ESBMC_assert(!signbit(nz + nz), "-0 + -0");
  __ESBMC_assert(!signbit(pz + nz), "+0 + -0");
  __ESBMC_assert(signbit(pz + pz), "+0 + +0");
  __ESBMC_assert(!signbit(nz - pz), "-0 - +0");
  __ESBMC_assert(!signbit(pz - pz), "+0 - +0");
  __ESBMC_assert(!signbit(fma(pz, -1.0, pz)), "fma(+0, -1, +0)");
  __ESBMC_assert(!signbit(fma(nz, 1.0, nz)), "fma(-0, 1, -0)");
  __ESBMC_assert(!signbit(fma(x, 1.0, -y)), "fma(x, 1, -x)");
  return 0;
}
