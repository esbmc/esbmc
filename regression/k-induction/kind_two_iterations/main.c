#include <assert.h>

unsigned nondet_uint(void);

// Two iterations of the loop are enough for the step.
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  while (x < n)
    x++;
  assert(x == n);
  return 0;
}
