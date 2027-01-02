#include <assert.h>

int other = 5;

void zero(int n, int (*a)[n])
{
  __ESBMC_requires(n > 0 && n < 8);
  __ESBMC_assigns(*a);
  __ESBMC_ensures((*a)[0] == 0);
  for (int i = 0; i < n; i++)
    (*a)[i] = 0;
}

int main(void)
{
  int b[4] = {1, 1, 1, 1};
  zero(4, &b);
  assert(b[0] == 0);
  assert(other == 5);
  return 0;
}
