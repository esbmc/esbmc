/* C17 6.5.9p4: complex values compare by component, so -0.0 equals 0.0. */
#include <assert.h>

int calls = 0;

_Complex double f(void)
{
  calls++;
  _Complex double r = 0.0;
  __real__ r = -0.0;
  return r;
}

int main(void)
{
  _Complex double z = 0.0;
  assert(f() == z);
  assert(calls == 1);
  assert(!(f() != f()));
  assert(calls == 3);
  return 0;
}
