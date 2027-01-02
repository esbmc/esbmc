#include <assert.h>
#include <stdlib.h>

// The claim is on a path that only the write opens, so the step has to check
// the write itself.
int main(void)
{
  int y = 7, *p = malloc(sizeof(int)), *q = &y;
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  *p = 1;
  if (y == 1)
    assert(0);
}
