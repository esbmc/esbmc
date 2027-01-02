#include <assert.h>

int x;
static int *p = &x;

// --enforce-contract checks f from any state, so p need not hold &x on entry.
void f(void)
{
  __ESBMC_ensures(p == &x);
  p = &x;
}

int main(void)
{
  f();
  return 0;
}
