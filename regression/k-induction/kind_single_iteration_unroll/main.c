#include <assert.h>

unsigned nondet_uint(void);

// The claim fails for n == 3. Bounded to one iteration, the step starts in a
// state that enters the loop and never reaches the claim.
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  __ESBMC_unroll(0);
  while (x < n)
    x++;
  assert(x != 3);
  return 0;
}
