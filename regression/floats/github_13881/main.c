#include <assert.h>
#include <fenv.h>
#include <math.h>

#define CHECK(expr, negative)                                                  \
  do                                                                           \
  {                                                                            \
    double d = (expr);                                                         \
    float f = (float)d;                                                        \
    assert(isinf(f));                                                          \
    assert(!!signbit(f) == (negative));                                        \
  } while (0)

#define CHECK_ALL()                                                            \
  do                                                                           \
  {                                                                            \
    CHECK(x / zero, 0);                                                        \
    CHECK(-x / zero, 1);                                                       \
    CHECK(x * inf, 0);                                                         \
    CHECK(-x * inf, 1);                                                        \
    CHECK(x + inf, 0);                                                         \
    CHECK(x - inf, 1);                                                         \
  } while (0)

int main(void)
{
  double x = 1e300, zero = 0.0, inf = INFINITY;

  fesetround(FE_TOWARDZERO);
  CHECK_ALL();
  /* A finite overflow still saturates in this mode. */
  assert(!isinf((float)x));

  fesetround(FE_DOWNWARD);
  CHECK_ALL();

  fesetround(FE_UPWARD);
  CHECK_ALL();

  return 0;
}
