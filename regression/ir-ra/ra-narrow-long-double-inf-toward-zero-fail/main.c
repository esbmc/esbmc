#include <assert.h>
#include <fenv.h>
#include <math.h>

long double nondet_ld(void);

int main(void)
{
  fesetround(FE_TOWARDZERO);
  long double x = nondet_ld();
  __ESBMC_assume(x == (long double)INFINITY);
  double d = (double)(x * 2.0L);
  assert(!isinf(d)); /* infinity stays infinity in every mode */
  return 0;
}
