#include <assert.h>

unsigned nondet_uint(void);

// The transition system is read off one iteration and models the rest itself, so
// a bound of one iteration does not hide the violation for n == 3.
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  while (x < n)
    x++;
  assert(x != 3);
  return 0;
}
