#include <assert.h>
#include <stdlib.h>
#include <string.h>

// The option assumes the claims on pointers. To assume that p is in an object
// that the step resolves would hide i == 7.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 9; i++)
  {
    char c = *p;
    char *t = p;
    p = q;
    q = t;
    assert(i != 7);
  }
  return 0;
}
