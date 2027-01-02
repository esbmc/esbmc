// The copy is under a condition, so Z3 gets the whole array. Z3 4.13 gives up
// on its own lambda there if the property does not hold.
#include <assert.h>
#include <stdlib.h>
#include <string.h>

int main()
{
  _Bool move;
  unsigned char *p = malloc(8);
  if (!p)
    return 0;
  p[0] = 1;
  if (move)
    memmove(p + 4, p, 4);
  assert(!move || p[4] == 1);
  return 0;
}
