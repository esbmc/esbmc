// The long double quotient of two ints is precise enough that rounding it to
// double is the same as rounding the exact quotient once.
#include <assert.h>

int main()
{
  int a = __VERIFIER_nondet_int(), b = __VERIFIER_nondet_int();
  __ESBMC_assume(a > 0 && a < 1000 && b < 0 && b > -1000);
  double q = (double)((long double)a / (long double)b);
  assert(q < 0);
  if (a == 14 && b == -7)
    assert(q == -2.0);
  if (a == -b)
    assert(q == -1.0);
  double z = (double)((long double)(a - a) / (long double)b);
  assert(z == 0 && __builtin_signbit(z));
}
