/* A nondeterministic rounding mode rounds a tie with an even floor,
 * 2^53 + 1, and one with an odd floor, -(2^53 + 3). */
#include <assert.h>

extern int __ESBMC_rounding_mode;
int nondet_int(void);
long long nondet_longlong(void);

int main(void)
{
  long long x = nondet_longlong();
  __ESBMC_assume(x == 9007199254740993LL || x == -9007199254740995LL);
  int m = nondet_int();
  __ESBMC_assume(m >= 0 && m <= 4);
  __ESBMC_rounding_mode = m;
  double d = (double)x;
  __ESBMC_rounding_mode = 0;
  if (x > 0)
    assert(d == (m == 1 || m == 2 ? 9007199254740994.0 : 9007199254740992.0));
  else
    assert(d == (m == 2 || m == 4 ? -9007199254740994.0 : -9007199254740996.0));
  return 0;
}
