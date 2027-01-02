// 16777217 / -2 is -8388608.5, which FE_UPWARD rounds to -8388608. Rounding
// the dividend up first would give -8388609.
#include <assert.h>
#include <fenv.h>

int main()
{
  int i = __VERIFIER_nondet_int();
  __ESBMC_assume(i >= 16777217 && i <= 16777219 && i != 16777218);
  fesetround(FE_UPWARD);
  float q = (float)((long double)i / (long double)-2);
  assert(q != -8388608.0f);
}
