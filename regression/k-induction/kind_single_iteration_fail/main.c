#include <assert.h>

unsigned nondet_uint(void);

// The claim fails for n == 0, without an iteration.
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  while (x < n)
    x++;
  assert(x != 0);
  return 0;
}
