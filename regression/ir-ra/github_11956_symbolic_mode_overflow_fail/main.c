#include <assert.h>
#include <fenv.h>
#include <math.h>

double nondet_double(void);
int nondet_int(void);

int main(void)
{
  int m = nondet_int();
  __ESBMC_assume(m == FE_TONEAREST || m == FE_TOWARDZERO);
  fesetround(m);
  double x = nondet_double();
  __ESBMC_assume(x > 1e308 && x < 1.5e308);
  assert(x * 10 != INFINITY); /* violated under FE_TONEAREST */
  return 0;
}
