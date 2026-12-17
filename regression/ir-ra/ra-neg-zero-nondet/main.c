#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  // A nondet double equal to 0.0 may be +0.0 or -0.0.
  double x = nondet_double();
  __ESBMC_assume(x == 0.0);
  assert(1.0 / x > 0 || 1.0 / x < 0);
  if (!signbit(x))
    assert(1.0 / x > 0);
  else
    assert(1.0 / x < 0);
  return 0;
}
