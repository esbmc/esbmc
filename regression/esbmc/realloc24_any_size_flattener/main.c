// A realloc of a symbolic size is not an array lambda here: the flattener
// crashed on one.
#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t m, i;
  _Bool b;
  char *p = malloc(200);
  char *q = malloc(50);
  if (!p || !q)
    return 0;
  __ESBMC_assume(m >= 1 && m < 300 && i < m && i < 50);
  p[i] = 4;
  q[i] = 6;
  char *r = realloc(b ? p : q, m);
  if (!r)
    return 0;
  assert(r[i] == (b ? 4 : 6));
  return 0;
}
