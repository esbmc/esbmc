#include <stdlib.h>

_Bool nondet_bool(void);

/* github #13181: when p is NULL, realloc(p, n) leaves q alone, so q leaks. */
int main(void)
{
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  _Bool null = nondet_bool();
  int *p = null ? NULL : q;
  p = realloc(p, 2 * sizeof(int));
  if (!p)
  {
    free(q);
    return 0;
  }
  free(p);
  return 0;
}
