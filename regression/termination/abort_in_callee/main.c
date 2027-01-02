/* The loop ends only where a function it calls aborts. */
#include <stdlib.h>

static void stop_at(unsigned i)
{
  if (i == 5)
    abort();
}

int main(void)
{
  unsigned i = 0;
  while (1)
    stop_at(++i);
}
