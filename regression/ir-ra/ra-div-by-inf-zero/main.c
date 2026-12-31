#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x >= -2.0 && x <= 2.0 && (x >= 1.0 || x <= -1.0));
  /* A finite value divided by infinity is a zero signed as the quotient. */
  __ESBMC_assert(x / INFINITY == 0.0, "x / INFINITY == 0.0");
  __ESBMC_assert(signbit(x / INFINITY) == signbit(x), "signbit(x / INFINITY) == signbit(x)");
  return 0;
}
