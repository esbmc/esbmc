#include <assert.h>
#include <fenv.h>
#include <math.h>

int main(void)
{
  fesetround(FE_TONEAREST);
  assert(nearbyint(2.5) == 2.0 && nearbyint(3.5) == 4.0);
  assert(nearbyint(-2.5) == -2.0 && signbit(nearbyint(-0.3)));
  fesetround(FE_UPWARD);
  assert(nearbyint(2.1) == 3.0 && nearbyint(-2.9) == -2.0);
  assert(signbit(nearbyint(-0.3)));
  fesetround(FE_DOWNWARD);
  assert(nearbyint(2.9) == 2.0 && nearbyint(-2.1) == -3.0);
  fesetround(FE_TOWARDZERO);
  assert(nearbyint(-2.9) == -2.0 && nearbyint(2.9) == 2.0);
  return 0;
}
