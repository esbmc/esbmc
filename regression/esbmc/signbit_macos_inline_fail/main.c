#include <assert.h>

/* What signbit() expands to in macOS's <math.h>. */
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

double nondet_double(void);

int main()
{
  double x = nondet_double();
  __ESBMC_assume(x > 1.0 || x < -1.0);
  assert(!__inline_signbitd(x));
}
