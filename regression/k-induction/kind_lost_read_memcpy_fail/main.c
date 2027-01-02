#include <stdlib.h>
#include <string.h>

// The model of memcpy reads through p, which leaves its object.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 9; i++)
  {
    char c;
    memcpy(&c, p, 1);
    char *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
