#include <assert.h>
#include <math.h>
double nondet_double(void);
float nondet_float(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x >= 1.0 && x <= 2.0);
  assert(x + 1e-20 == x);
  assert(x - 1e-20 == x);
  assert(1e-20 - x == -x);
  double y = nondet_double();
  __ESBMC_assume(y >= -2.0 && y <= -1.0);
  assert(y + 1e-20 == y);
  float f = nondet_float();
  __ESBMC_assume(f >= 1.0f && f <= 2.0f);
  assert(f + 1e-10f == f);
  return 0;
}
