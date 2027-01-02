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
  __ESBMC_assume(x == 9007199254740992.0); /* 2^53 */
  assert(x + 1.0 != x); /* 2^53 + 1 rounds to 2^53 */
  return 0;
}
