/* IEEE 754-2019 6.3: an exact zero sum is -0 under roundTowardNegative and +0
 * otherwise, except that x + x keeps the sign of a zero x. */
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
  int dn = m == FE_DOWNWARD;
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(isfinite(x) && x != 0.0);
  double y = x, pz = 0.0, nz = -0.0;

  __ESBMC_assert(!!signbit(x - y) == dn, "x - x");
  __ESBMC_assert(!!signbit(x + -y) == dn, "x + -x");
  __ESBMC_assert(signbit(nz + nz), "-0 + -0");
  __ESBMC_assert(!!signbit(pz + nz) == dn, "+0 + -0");
  __ESBMC_assert(!signbit(pz + pz), "+0 + +0");
  __ESBMC_assert(signbit(nz - pz), "-0 - +0");
  __ESBMC_assert(!!signbit(pz - pz) == dn, "+0 - +0");
  __ESBMC_assert(!!signbit(fma(pz, -1.0, pz)) == dn, "fma(+0, -1, +0)");
  __ESBMC_assert(signbit(fma(nz, 1.0, nz)), "fma(-0, 1, -0)");
  __ESBMC_assert(!!signbit(fma(x, 1.0, -y)) == dn, "fma(x, 1, -x)");
  return 0;
}
