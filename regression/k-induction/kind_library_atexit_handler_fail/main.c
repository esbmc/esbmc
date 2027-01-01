#include <assert.h>
#include <stdlib.h>

void handler(void)
{
  assert(0);
}

// The havoc of the loop leaves the step no target for the registered pointer,
// so symex skips the call exit() makes; the points-to sets still know the
// handler.
int main(void)
{
  void (*a)(void) = handler, (*b)(void) = handler;
  for (int i = 0; i < 6; i++)
  {
    void (*t)(void) = a;
    a = b;
    b = t;
  }
  atexit(a);
  exit(0);
}
