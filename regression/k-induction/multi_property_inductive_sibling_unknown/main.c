/* y != 3 is not 1-inductive, but y repeats every two iterations (#11191). */
#include <assert.h>
int nondet_int(void);
int main(void)
{
  int x = nondet_int(), y = 0;
  __ESBMC_assume(x > 0);
  while (nondet_int())
  {
    assert(x > 0);
    assert(y != 3);
    y = 1 - y;
  }
  return 0;
}
