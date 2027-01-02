/* 1.0 / 0.0 is inf and 1.0 / -0.0 is -inf, but the solver's 1 / 0 is one real,
 * which says nothing about either quotient. */
#include <assert.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double z = __VERIFIER_nondet_double();
  double n = __VERIFIER_nondet_double();
  __ESBMC_assume(z == 0.0 && !signbit(z));
  __ESBMC_assume(n == 0.0 && signbit(n));
  double p = 1.0 / z;
  double m = 1.0 / n;
  assert(!(p > 5.0 && m < -5.0));
  return 0;
}
