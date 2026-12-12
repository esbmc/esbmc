// x can hold 2^53 + 1 only if nondet_longlong returns long long (#11889).
// Rounded upward it converts to 2^53 + 2.
#include <assert.h>
#include <fenv.h>

int main(void)
{
  long long x = nondet_longlong();
  __ESBMC_assume(x == 9007199254740993LL);
  if (nondet_bool())
    fesetround(FE_UPWARD);
  double d = (double)x;
  assert(d == 9007199254740992.0);
  return 0;
}
