#include <stdlib.h>
#include <string.h>

char get(char *s)
{
  return *s;
}

// The read is in a function that the loop calls.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 9; i++)
  {
    get(p);
    char *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
