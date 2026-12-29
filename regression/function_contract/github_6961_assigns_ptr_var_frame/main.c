#include <stdlib.h>
#define N 4

void clr(int *p)
{
  __ESBMC_requires(p != 0);
  __ESBMC_assigns(p);
  __ESBMC_ensures(p[0] == 0 && p[1] == 0);

  for (int i = 0; i < N; i++)
    p[i] = 0;
}

int main(void)
{
  int b[N], other[N];
  int *q = b;
  b[1] = 7;
  other[1] = 7;
  clr(q);
  __ESBMC_assert(b[0] == 0 && b[1] == 0, "stated by the ensures clause");
  __ESBMC_assert(other[1] == 7, "not reachable from the argument");

  int *h = malloc(N * sizeof(int));
  if (h == NULL)
    return 1;
  clr(h);
  __ESBMC_assert(h[1] == 0, "stated by the ensures clause");
  free(h);
  return 0;
}
