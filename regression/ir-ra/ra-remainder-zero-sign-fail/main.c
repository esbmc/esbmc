#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  double y = nondet_double();
  __ESBMC_assume(x == -6.0 && y == 3.0);
  // remainder(-6.0, 3.0) is -0.0.
  assert(!signbit(remainder(x, y)));
  return 0;
}
