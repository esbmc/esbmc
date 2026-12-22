#include <assert.h>

int calls = 0;

_Complex double f(void)
{
  calls++;
  return 1.0 + 2.0i;
}

int main(void)
{
  _Complex double n = -f();
  assert(calls == 1);
  assert(__imag__ n == 2.0);
  return 0;
}
