// Two blocks that may have grown are merged, so Z3 gets the whole array: a
// lambda of its own, as a quantified axiom takes over 40 s here.
#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t n, i;
  _Bool grow;
  __ESBMC_assume(n >= 1 && n < 1000 && i < n);
  char *p = malloc(n);
  if (!p)
    return 0;
  p[i] = 7;
  if (grow)
  {
    char *q = realloc(p, n + n);
    if (!q)
      return 0;
    p = q;
    p[n] = 1;
  }
  if (grow)
  {
    char *q = realloc(p, 4 * n);
    if (!q)
      return 0;
    p = q;
  }
  assert(p[i] == 7);
  return 0;
}
