#include <assert.h>

extern int __ESBMC_rounding_mode;
int nondet_int(void);
long long nondet_longlong(void);

int main(void)
{
  long long x = nondet_longlong();
  __ESBMC_assume(x == -9007199254740995LL);
  int m = nondet_int();
  __ESBMC_assume(m >= 0 && m <= 4);
  __ESBMC_rounding_mode = m;
  double d = (double)x;
  __ESBMC_rounding_mode = 0;
  assert(m != 0 || d == -9007199254740994.0);
  return 0;
}
