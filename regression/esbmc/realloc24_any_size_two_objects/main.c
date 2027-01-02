#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t n, m, i;
  _Bool first;
  __ESBMC_assume(n >= 1 && n < 1000000 && m >= 1 && m < 1000000);
  int *a = malloc(n * sizeof(int));
  int *b = malloc(m * sizeof(int));
  if (!a || !b)
    return 0;
  __ESBMC_assume(i < n && i < m);
  a[i] = 7;
  b[i] = 8;
  int *q = realloc(first ? a : b, (n + m) * sizeof(int));
  if (!q)
    return 0;
  assert(q[i] == (first ? 7 : 8));
  return 0;
}
