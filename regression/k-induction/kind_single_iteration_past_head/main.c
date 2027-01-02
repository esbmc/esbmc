#include <assert.h>

unsigned nondet_uint(void);

// The loop is entered at its test, which is also its back edge: bounded to one
// iteration, the step never runs the body.
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  goto test;
body:
  x++;
  assert(x != 3);
test:
  if (x < n)
    goto body;
  return 0;
}
