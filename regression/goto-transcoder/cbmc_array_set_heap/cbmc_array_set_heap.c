#include <stdlib.h>

int main(void)
{
  unsigned char *p = malloc(4);
  if (!p)
    return 0;
  p[0] = 1;
  __CPROVER_array_set(p + 1, 300);
  __CPROVER_assert(p[0] == 1 && p[1] == 44 && p[3] == 44, "byte fill");
  int *q = malloc(2 * sizeof(int));
  if (!q)
    return 0;
  __CPROVER_array_set(q, 0);
  __CPROVER_assert(q[1] == 0, "zero fill");
  return 0;
}
