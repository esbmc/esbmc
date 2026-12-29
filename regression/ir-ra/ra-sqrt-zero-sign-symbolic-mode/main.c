#include <assert.h>
#include <fenv.h>
#include <math.h>

double nondet_double(void);
int nondet_int(void);

int main(void)
{
  int mode = nondet_int();
  __ESBMC_assume(mode == FE_UPWARD || mode == FE_TONEAREST);
  fesetround(mode);
  double z = nondet_double();
  __ESBMC_assume(z == 0.0 && signbit(z));
  double r = sqrt(z);
  // Only a zero result is -0.0.
  assert(!!signbit(r) == (r <= 0.0));
  return 0;
}
