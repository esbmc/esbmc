#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double z = nondet_double();
  __ESBMC_assume(z == 0.0);
  // IEEE 754-2019 6.3: squareRoot(-0.0) is -0.0.
  assert(!!signbit(sqrt(z)) == !!signbit(z));
  return 0;
}
