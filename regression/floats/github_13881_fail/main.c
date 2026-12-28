#include <assert.h>
#include <fenv.h>
#include <math.h>

int main(void)
{
  fesetround(FE_TOWARDZERO);
  double x = 1e300, zero = 0.0;
  double d = x / zero;
  float f = (float)d;
  assert(!isinf(f));
  return 0;
}
