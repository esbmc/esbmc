#include <assert.h>
#include <fenv.h>

int main(void)
{
  long long x = nondet_longlong();
  __ESBMC_assume(x >= 9007199254740993LL && x <= 9007199254740993LL);
  fesetround(FE_UPWARD);
  double up = (double)x;
  fesetround(FE_DOWNWARD);
  double down = (double)x;
  assert(up == 9007199254740994.0);
  assert(down == 9007199254740992.0);
  return 0;
}
