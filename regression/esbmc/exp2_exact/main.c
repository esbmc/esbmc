#include <assert.h>
#include <math.h>

int main(void)
{
  assert(exp2(3.0) == 8.0);
  assert(exp2(-1.0) == 0.5);
  assert(exp2(1023.0) == 0x1p1023 && isinf(exp2(1024.0)));
  assert(exp2(-INFINITY) == 0.0 && isnan(exp2(NAN)));
  double root = exp2(0.5);
  assert(root > 1.414 && root < 1.415);
  return 0;
}
