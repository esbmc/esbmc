// The quotient is not exact: 1 / 3 is rounded.
#include <assert.h>

int main()
{
  int a = __VERIFIER_nondet_int(), b = __VERIFIER_nondet_int();
  __ESBMC_assume(a > 0 && a < 1000 && b > 0 && b < 1000);
  double q = (double)((long double)a / (long double)b);
  assert(q * b == a);
}
