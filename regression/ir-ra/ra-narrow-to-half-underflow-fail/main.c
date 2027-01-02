#include <assert.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 1e-10 && x < 1e-9);
  assert((double)(_Float16)x > 0.0); /* below half of 2^-24: zero */
  return 0;
}
