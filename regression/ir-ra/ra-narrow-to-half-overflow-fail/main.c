#include <assert.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x > 1e6 && x < 1e7);
  assert((double)(_Float16)x < 2e7); /* past 65504: infinity */
  return 0;
}
