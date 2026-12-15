#include <assert.h>
#include <fenv.h>
#include <math.h>

double nondet_double(void);
int nondet_int(void);

int main(void)
{
  int m = nondet_int();
  __ESBMC_assume(m == FE_TONEAREST || m == FE_TOWARDZERO);
  fesetround(m);
  double x = nondet_double();
  __ESBMC_assume(x >= 1.0 && x <= 2.0);
  double y = x * 3.0;
  assert(y > 2.9 && y < 6.1);
  double z = x * 1e300 * 10.0;
  assert(z > 1e300); /* any mode rounds a finite overflow up to DBL_MAX or inf */
  return 0;
}
