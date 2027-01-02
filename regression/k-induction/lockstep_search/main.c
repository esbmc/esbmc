// The arithmetic of the candidate raises no overflow claim.
#include <assert.h>
#include <stdlib.h>
unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 1000);
  char *s = malloc(n);
  __ESBMC_assume(s != 0);
  s[n - 1] = 0;
  unsigned j = 0, t = 0;
  while (s[j] != 0)
  {
    j++;
    t += 2;
  }
  assert(t == 2 * j);
  return 0;
}
