/* #11808: nextafter(1.0, 2.0) is not a float, so (float)d rounds to 1.0f. */
#include <assert.h>
double nondet_double(void);
int main(void)
{
  double d = nondet_double();
  __ESBMC_assume(d > 1 && d < 2);
  float f = (float)d;
  assert((double)f == d);
}
