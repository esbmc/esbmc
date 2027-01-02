// #8090: p is initialised to g, not h, so claiming it calls h fails.
#include <assert.h>

int g(int x)
{
  return x;
}

int h(int x)
{
  return x + 1;
}

int (*p)(int) = g;

int main(void)
{
  static int (*r)(int) = h;
  assert(r(1) == 2);
  assert(p(1) == 2);
  return 0;
}
