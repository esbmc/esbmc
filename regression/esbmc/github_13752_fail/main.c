#include <assert.h>

static int a(void)
{
  return 1;
}
static int b(void)
{
  return 2;
}

unsigned long nondet_ulong(void);

int main(void)
{
  unsigned long n = nondet_ulong();
  __ESBMC_assume(n == (unsigned long)a || n == (unsigned long)b);
  int (*fn)(void) = (int (*)(void))n;
  assert(fn() == 1);
}
