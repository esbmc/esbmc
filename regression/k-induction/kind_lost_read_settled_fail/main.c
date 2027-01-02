#include <assert.h>
#include <stdlib.h>
#include <string.h>

// The base case refutes the read for i == 1, so the step skips its claims. It
// must still reach i == 7.
int main(void)
{
  char *p = malloc(3), *q = malloc(3), *bad;
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 9; i++)
  {
    char *r = i == 1 ? bad : p;
    char c = *r;
    char *t = p;
    p = q;
    q = t;
    assert(i != 7);
  }
  return 0;
}
