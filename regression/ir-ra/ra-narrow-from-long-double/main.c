#include <assert.h>

long double nondet_ld(void);

int main(void)
{
  long double x = nondet_ld();
  __ESBMC_assume(x >= 0.0L && x <= 1000.0L);
  double d = (double)x;
  assert(d >= 0.0 && d <= 1001.0);
  if (x == 5.0L)
    assert(d == 5.0);
  return 0;
}
