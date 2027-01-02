// #11265: memmove within one malloc'd object of symbolic size reads every
// source byte before it writes, so shifting right by one keeps the old bytes.
#include <stdlib.h>
#include <string.h>
unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 2 && n <= 16);
  char *buf = malloc(n);
  __ESBMC_assume(buf != NULL);
  memset(buf, 7, n);
  memset(buf, 3, 1);
  memmove(buf + 1, buf, n - 1);
  unsigned i = nondet_uint();
  __ESBMC_assume(i < n);
  __ESBMC_assert(buf[i] == (i <= 1 ? 3 : 7), "shifted");
  free(buf);
  return 0;
}
