#include <assert.h>
#include <stdlib.h>

struct buf
{
  int n;
  int d[];
};

int other = 5;

void zero(struct buf *p)
{
  __ESBMC_requires(p->n > 0 && p->n < 4);
  __ESBMC_assigns(p->d);
  __ESBMC_ensures(p->d[0] == 0);
  for (int i = 0; i < p->n; i++)
    p->d[i] = 0;
}

int main(void)
{
  struct buf *p = malloc(sizeof(struct buf) + 4 * sizeof(int));
  if (!p)
    return 0;
  p->n = 3;
  p->d[0] = 1;
  zero(p);
  assert(p->d[0] == 0);
  assert(other == 5);
  return 0;
}
