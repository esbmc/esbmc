#include <assert.h>
#include <stdlib.h>

int nondet_int(void);

// exit() links the loop over the atexit handlers, which calls through a
// function pointer. With no handler registered it must not cost the inductive
// step.
int main(void)
{
  unsigned x = 0, y = 0;
  while (1)
  {
    x++;
    y++;
    assert(x == y);
    if (nondet_int())
      exit(0);
  }
}
