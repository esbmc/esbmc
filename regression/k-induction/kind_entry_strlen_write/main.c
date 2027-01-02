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
  size_t l = strlen(s);
  if (l != 0)
    s[l - 1] = 'x';
}
