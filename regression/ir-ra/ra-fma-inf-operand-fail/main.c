#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  __ESBMC_assert(fma(x, 2.0, -1e308) != INFINITY, "inf factor");
  return 0;
}
