#include <assert.h>
#include <stdlib.h>

_Bool nondet_bool(void);

/* github #13181: realloc(p, n) with p NULL on some paths only. */
int main(void)
{
  int *q = malloc(sizeof(int));
  if (!q)
    return 0;
  *q = 7;
  _Bool null = nondet_bool();
  int *p = null ? NULL : q;
  p = realloc(p, 2 * sizeof(int));
  if (!p)
  {
    free(q);
    return 0;
  }
  if (null)
    free(q);
  else
    assert(p[0] == 7);
  free(p);
  return 0;
}
