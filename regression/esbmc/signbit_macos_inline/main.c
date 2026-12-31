#include <assert.h>

/* What signbit() expands to in macOS's <math.h>. */
static inline int __inline_signbitf(float x)
{
  union
  {
    float f;
    unsigned int u;
  } u;
  u.f = x;
  return (int)(u.u >> 31);
}

static inline int __inline_signbitd(double x)
{
  union
  {
    double f;
    unsigned long long u;
  } u;
  u.f = x;
  return (int)(u.u >> 63);
}

/* Bodiless: the layout of long double depends on the target. */
int __inline_signbitl(long double x);

int main()
{
  float f = 2.0f;
  double d = 2.0;
  long double l = 2.0L;
  assert(!__inline_signbitf(f));
  assert(!__inline_signbitd(d));
  assert(!__inline_signbitl(l));
}
