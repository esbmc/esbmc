#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t n, i;
  int x = 1;
  __ESBMC_assume(n >= 1 && n < 1000000 && i < n);
  int **p = malloc(n * sizeof(int *));
  if (!p)
    return 0;
  p[i] = &x;
  int **q = realloc(p, (n + 1) * sizeof(int *));
  if (!q)
    return 0;
  *q[i] = 2;
  assert(x == 1);
  return 0;
}
