#include <float.h>
#include <math.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  __ESBMC_assume(x > DBL_MAX);
  /* x is +inf: subtracting, halving or negating a finite value keeps it
     infinite. */
  __ESBMC_assert(x - 1e308 == INFINITY, "x - 1e308 == INFINITY");
  __ESBMC_assert(x / 2 == INFINITY, "x / 2 == INFINITY");
  __ESBMC_assert(x * -2.0 == -INFINITY, "x * -2.0 == -INFINITY");
  __ESBMC_assert(-x + 1e308 == -INFINITY, "-x + 1e308 == -INFINITY");
  return 0;
}
