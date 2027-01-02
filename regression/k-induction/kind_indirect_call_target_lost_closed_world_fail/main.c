#include <assert.h>

void h(void)
{
  assert(0);
}

// --closed-world-fnptr takes a call without a target for unreachable, but in the
// inductive step the havoc of the loop may have dropped the target.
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
