/* abort_in_callee with a counter that never reaches the value that aborts. */
#include <stdlib.h>

static void stop_at(unsigned i)
{
  if (i == 7000)
    abort();
}

int main(void)
{
  unsigned i = 0;
  while (1)
  {
    i = i < 5000 ? i + 1 : 1;
    stop_at(i);
  }
}
