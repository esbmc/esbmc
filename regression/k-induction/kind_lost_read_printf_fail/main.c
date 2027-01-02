#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// printf reads the string at p, which leaves its object.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  p[2] = q[2] = 0;
  for (int i = 0; i < 9; i++)
  {
    printf("%s", p);
    char *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
