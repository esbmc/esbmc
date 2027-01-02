#include <assert.h>

int nondet_int(void);

int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n >= 0 && n <= 4);
  int i = 0;
  while (i < n)
    i++;
  assert(i <= 4);
  return 0;
}
