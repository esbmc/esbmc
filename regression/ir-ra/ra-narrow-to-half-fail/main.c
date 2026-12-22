#include <assert.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 0.09 && x < 0.11);
  assert((double)(_Float16)x == x); /* e.g. 0.1 rounds to 0.0999755859375 */
  return 0;
}
