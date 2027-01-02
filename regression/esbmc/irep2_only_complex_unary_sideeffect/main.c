#include <assert.h>

int calls = 0;

_Complex double f(void)
{
  calls++;
  return 1.0 + 2.0i;
}

int main(void)
{
  /* The operand of each operator below performs a side effect, and the lowering
     reads it once per component, so it has to be bound to a temporary first. */
  _Complex double n = -f();
  assert(calls == 1);
  _Complex double c = ~f();
  assert(calls == 2);

  return 0;
}
