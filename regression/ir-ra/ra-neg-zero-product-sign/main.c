#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double a = nondet_double();
  __ESBMC_assume(a == -2.0);
  // -2.0 * 0.0 is -0.0, and (-0.0) * -3.0 is +0.0 (IEEE 754 6.3).
  double z = a * 0.0;
  double w = z * -3.0;
  assert(1.0 / z < 0);
  assert(!signbit(w));
  assert(signbit(a * -0.0) == 0);
  return 0;
}
