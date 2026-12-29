#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double z = nondet_double();
  __ESBMC_assume(z == 0.0);
  double y = nondet_double();
  __ESBMC_assume(y >= 1.0 && y <= 8.0);
  // IEEE 754-2019 6.3: a quotient is negative iff exactly one operand is.
  assert(!!signbit(z / y) == !!signbit(z));
  assert(!!signbit(z / -y) == !signbit(z));
  return 0;
}
