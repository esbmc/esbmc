#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double y = nondet_double();
  __ESBMC_assume(y <= -1.0 && y >= -8.0);
  // 0.0 / y is -0.0.
  assert(!signbit(0.0 / y));
  return 0;
}
