#include <assert.h>
#include <stdlib.h>

// Every other round enters the inner loop at i == 2, where i >= 2 ends it
// before p[2] is read. The step records whether the loop is entered and may
// read p[2] there. Taking the check of that read, which the base case never
// runs, for a hypothesis hides those rounds, and with them j == 10.
int main(void)
{
  char *p = malloc(2);
  if (!p)
    return 0;
  p[0] = 1;
  p[1] = 9;
  for (unsigned j = 0; j < 12; j++)
  {
    unsigned i = (j & 1) * 2;
    while (1)
    {
      if (p[0] == 7)
        break;
      if (i >= 2)
        break;
      if (p[i] == 9)
        break;
      if (p[i] == 8)
        break;
      i++;
    }
    assert(j != 10);
  }
  return 0;
}
