#include <assert.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 0.0 && x < 1000.0);
  assert(x / 2.0 == 1.0);
  return 0;
}
