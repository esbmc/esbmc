#include <assert.h>

void h(void)
{
  assert(0);
}

// The havoc of the loop leaves symex no target for the call in the inductive
// step, which skips it instead of disabling the step: a false proof at k = 2.
int main(void)
{
  void (*a)(void) = h, (*b)(void) = h;
  for (int i = 0; i < 6; i++)
  {
    void (*t)(void) = a;
    a = b;
    b = t;
  }
  a();
}
