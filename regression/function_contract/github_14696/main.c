#include <assert.h>

int x, y;
int *p = &x;

void f(void)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(p == &y);
  p = &y;
}

int main(void)
{
  f();
  assert(p == &y);
  return 0;
}
