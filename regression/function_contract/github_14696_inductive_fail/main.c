#include <assert.h>

int x = 1, y = 2;
int *p = &x;
int nondet_int(void);

void f(void)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(p == &x || p == &y);
  p = &y;
}

int main(void)
{
  if (nondet_int())
    f();
  unsigned i = 0;
  while (1)
  {
    int v = *p;
    assert(!(i == 5 && p == &y));
    i++;
    if (i == 8)
      i = 0;
  }
}
