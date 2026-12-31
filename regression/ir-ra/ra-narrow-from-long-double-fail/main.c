#include <assert.h>

long double nondet_ld(void);

int main(void)
{
  long double x = nondet_ld();
  __ESBMC_assume(x > 0.09L && x < 0.11L);
  assert((long double)(double)x == x); /* e.g. 0.1L */
  return 0;
}
