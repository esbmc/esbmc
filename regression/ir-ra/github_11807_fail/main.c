/* #11807: x + 1.0 rounds back to x once ulp(x) > 2, so the assertion fails
 * (e.g. x = 18034228910620680). */
#include <assert.h>
double nondet_double(void);
int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 1e16 && x < 2e16);
  assert(x + 1.0 != x);
}
