/* A NaN component makes a complex value unequal to itself. */
#include <assert.h>

_Complex double f(void)
{
  _Complex double r = 0.0;
  __real__ r = __builtin_nan("");
  return r;
}

int main(void)
{
  _Complex double z = f();
  assert(f() == z);
  return 0;
}
