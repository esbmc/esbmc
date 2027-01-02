#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t n, i;
  __ESBMC_assume(n >= 1 && n < 1000000 && i < n);
  int *p = malloc(n * sizeof(int));
  if (!p)
    return 0;
  p[i] = 7;
  int *q = realloc(p, (n + 1) * sizeof(int));
  if (!q)
    return 0;
  assert(q[i] == 7);
  return 0;
}
