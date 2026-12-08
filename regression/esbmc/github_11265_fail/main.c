// #11265: the bytes from k on are 2, so claiming 3 fails.
#include <stdlib.h>
#include <string.h>
unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint(), k = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 12 && k <= n);
  char *buf = malloc(n);
  __ESBMC_assume(buf != NULL);
  memset(buf + k, 2, n - k);
  memset(buf, 1, k);
  unsigned i = nondet_uint();
  __ESBMC_assume(i < n);
  __ESBMC_assert(buf[i] == (i < k ? 1 : 3), "filled");
  free(buf);
  return 0;
}
