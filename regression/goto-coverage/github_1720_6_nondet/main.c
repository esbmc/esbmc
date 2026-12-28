// As github_1720_6 with b nondet: !b becomes satisfiable, but a + b is only
// evaluated when b is true, so !(a + b) still cannot hold: 7 of 8.
#include <stdio.h>
#include <assert.h>
#include <stdbool.h>

bool func() { return notdet_bool(); }

int main()
{
  bool a = nondet_bool();
  bool b = nondet_bool();

  if (b && (a || func()) && a+b)
  {
    assert(1);
  }
  else
    assert(0);
}
