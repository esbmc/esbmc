#include <fenv.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x >= 1.0 && x <= 2.0);
  __ESBMC_assert(x + 1e-15 == x, "above half an ulp");
  fesetround(FE_UPWARD);
  __ESBMC_assert(x + 1e-20 == x, "rounds up");
  return 0;
}
