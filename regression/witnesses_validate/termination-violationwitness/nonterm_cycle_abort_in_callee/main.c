// The loop ends where a function it calls aborts, so the witness is wrong.
#include <stdlib.h>
static void f(unsigned i)
{
  if (i == 50)
    abort();
}
int main(void)
{
  unsigned i = 0;
  while (1)
  {
    i++;
    f(i);
  }
}
