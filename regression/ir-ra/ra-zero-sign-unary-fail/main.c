#include <assert.h>
#include <math.h>
double nondet_double(void);
int main(void)
{
  double z = nondet_double();
  __ESBMC_assume(z == 0.0);
  assert(!(!!signbit(-z) == !signbit(z)));
  assert(!(!signbit(fabs(z))));
  double x = nondet_double();
  __ESBMC_assume(x >= -0.4 && x <= -0.1);
  assert(!(signbit(nearbyint(x)) && nearbyint(x) == 0.0));
  double y = nondet_double();
  __ESBMC_assume(y >= 0.1 && y <= 0.4);
  assert(!(!signbit(nearbyint(y))));
  return 0;
}
