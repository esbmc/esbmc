#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > 1e308 && x < 1.5e308);
  /* The exact results exceed DBL_MAX; IEEE 754 7.4 rounds them to infinity. */
  __ESBMC_assert(x * 10 != INFINITY, "x * 10 != INFINITY");
  return 0;
}
