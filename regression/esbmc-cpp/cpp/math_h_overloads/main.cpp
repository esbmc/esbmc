#include <math.h>
#include <assert.h>

int main()
{
  double d = -0.5;
  float f = -2.5f;
  assert(abs(d) == 0.5 && abs(f) == 2.5f && abs(-3) == 3);
  assert(sizeof(sqrt(f)) == sizeof(float) && pow(2, 3) == 8);

  double n = nan("");
  assert(isnan(n) && !isnan(f) && !isfinite(n) && isinf(INFINITY));
  assert(signbit(d) && isnormal(f) && fpclassify(n) == FP_NAN);
  assert(isgreater(2.0, 1.0) && isless(1, 2) && isunordered(n, d));
}
