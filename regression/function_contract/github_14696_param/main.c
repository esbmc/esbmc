#include <assert.h>

int x, y;

void f(int **pp)
{
  __ESBMC_assigns(pp);
  __ESBMC_ensures(*pp == &x || *pp == &y);
  *pp = &y;
}

int main(void)
{
  int *p = &x;
  int **q = &p;
  f(q);
  assert(p == &x || p == &y);
  return 0;
}
