#include <assert.h>
#include <stdlib.h>
#include <string.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 1000);
  char *s = malloc(n);
  __ESBMC_assume(s != 0);
  s[n - 1] = 0;
  size_t i;
  for (unsigned r = 0; r < 2; r++)
  {
    i = 0;
    while (s[i] != 0)
      i++;
    assert(i != 4);
  }
}
