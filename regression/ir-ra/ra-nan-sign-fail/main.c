#include <assert.h>
#include <math.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(isinf(x));
  double n = x - x;
  // Negation flips the sign of a NaN, so the two never agree.
  assert(!signbit(n) == !signbit(-n));
  return 0;
}
