#include <assert.h>

extern double __VERIFIER_nondet_double(void);

int main(void)
{
  double x = __VERIFIER_nondet_double();
  double y = __VERIFIER_nondet_double();
  __ESBMC_assume(x == 1.0 && y == 2.0);
  assert(x + y == 4.0);
  return 0;
}
