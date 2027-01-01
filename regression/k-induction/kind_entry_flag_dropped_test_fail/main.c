#include <assert.h>
#include <stdlib.h>

// Every other round has skip set and leaves the inner loop before p[2] is read.
// The entry flag reads it all the same, as a test on what the loop leaves alone
// is dropped from it. Taking that check for a hypothesis hides those rounds,
// and with them j == 10.
int main(void)
{
  char *p = malloc(2);
  if (!p)
    return 0;
  p[0] = 1;
  p[1] = 9;
  for (unsigned j = 0; j < 12; j++)
  {
    unsigned skip = j & 1, q = skip * 2, i = 0;
    while (1)
    {
      if (skip)
        break;
      if (i >= 2)
        break;
      if (p[q] == i)
        break;
      i++;
    }
    assert(j != 10);
  }
  return 0;
}
