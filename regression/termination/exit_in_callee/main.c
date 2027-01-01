/* The loop ends only where a function it calls exits, past a skipped loop. */
#include <stdlib.h>

static void stop_at(unsigned i, unsigned n)
{
  while (n > 0)
    n--;
  if (i == 5)
    exit(0);
}

int main(void)
{
  unsigned i = 0;
  while (1)
    stop_at(++i, 0);
}
