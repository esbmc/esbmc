#include <stdlib.h>
#include <string.h>

// kind_lost_read_fail with fewer iterations: p and q stay in their objects.
int main(void)
{
  char *p = malloc(3), *q = malloc(3);
  if (!p || !q)
    return 0;
  memset(p, 1, 3);
  memset(q, 1, 3);
  for (int i = 0; i < 6; i++)
  {
    char c = *p;
    char *t = p + 1;
    p = q;
    q = t;
  }
  return 0;
}
