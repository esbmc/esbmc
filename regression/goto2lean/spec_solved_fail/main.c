#include <assert.h>
int nondet_int(void);

int main(void)
{
  int a = nondet_int(), b = nondet_int();
  __ESBMC_assume(a >= -7 && a <= -7);
  __ESBMC_assume(b >= 0 && b <= 0);
  // Shows spec_solved's assertions are not vacuous: a % 0 is -7 here, not 0.
  assert(a % b == 0);
  return 0;
}
