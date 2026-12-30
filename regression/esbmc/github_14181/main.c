#include <assert.h>
#include <math.h>

int main(void)
{
  double large = acosh(1e200);
  assert(large > 461.21 && large < 461.22);
  double near_one = acosh(1.0 + 0x1p-40);
  assert(near_one > 1.348e-6 && near_one < 1.349e-6);
  double three = acosh(3.0);
  assert(three > 1.762 && three < 1.763);
  assert(acosh(1.0) == 0.0);
  assert(isnan(acosh(0.5)));
  assert(isnan(acosh(-1e200)));
  assert(isinf(acosh(INFINITY)));
}
