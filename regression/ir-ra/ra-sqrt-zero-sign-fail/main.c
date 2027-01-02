#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double z = nondet_double();
  __ESBMC_assume(z == 0.0);
  // sqrt(-0.0) is -0.0.
  assert(!signbit(sqrt(z)));
  return 0;
}
