#include <assert.h>

int x, y;
int *p = &x;

void f(void)
{
  __ESBMC_ensures(p == &x || p == &y);
  p = &y;
}

int main(void)
{
  f();
  assert(p == &x || p == &y);
  return 0;
}
