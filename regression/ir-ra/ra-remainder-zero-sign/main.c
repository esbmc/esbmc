#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  double y = nondet_double();
  __ESBMC_assume((x == -6.0 || x == 6.0) && y == 3.0);
  // IEEE 754-2019 5.3.1: a zero remainder has the sign of x.
  double r = remainder(x, y);
  assert(r == 0.0 && !!signbit(r) == (x < 0.0));
  return 0;
}
