/* #12428: the negation of a call stayed a complex-typed operator, which the
   solver has no sort for. Each call must still be evaluated once. */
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
  assert(__real__ n == -1.0 && __imag__ n == -2.0);

  _Complex double c = ~f();
  assert(calls == 2);
  assert(__real__ c == 1.0 && __imag__ c == -2.0);
  return 0;
}
