#include <assert.h>
#include <math.h>

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  __ESBMC_assume(x >= -1000.0 && x <= 1000.0);
  double h = (double)(_Float16)x;
  assert(h >= x - 1.0 && h <= x + 1.0);
  if (x == 5.0)
    assert(h == 5.0);
  if (x == 0.0)
    assert(h == 0.0 && !signbit(h) == !signbit(x));

  double inf = nondet_double();
  __ESBMC_assume(inf > 1.7976931348623157e308);
  assert((double)(_Float16)inf == inf);

  double any = nondet_double();
  assert(!isnan(any) || isnan((double)(_Float16)any));
  return 0;
}
