#include <fenv.h>
#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

struct S
{
  double v;
};

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  /* inf - inf is NaN, never infinite, also once stored to memory. */
  struct S s = {x - x};
  __ESBMC_assert(s.v != INFINITY, "stored NaN is not inf");
  __ESBMC_assert(sqrt(x) == INFINITY, "sqrt(inf) is inf");
  return 0;
}
