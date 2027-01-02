#include <assert.h>
#include <math.h>

static int near(float a, float b)
{
  return fabsf(a - b) <= 1e-5f;
}

int main(void)
{
  assert(powf(2, 10) == 1024 && powf(0, 0) == 1 && isinf(powf(1e30f, 2)));
  /* The squares do not fit in a float. */
  assert(hypotf(3, 4) == 5 && !isinf(hypotf(1e30f, 1e30f)));
  assert(near(atanf(1), 0.785398f) && near(atan2f(1, -1), 2.356194f));
  assert(tanf(0) == 0 && near(tanf(0.5f), 0.546302f));
  assert(near(sinhf(1), 1.175201f) && near(coshf(1), 1.543081f));
  assert(asinhf(0) == 0 && acoshf(1) == 0 && isnan(acoshf(0.5f)));
  assert(near(log2f(8), 3) && log10f(1) == 0);
  return 0;
}
