// #11265: memcpy with a symbolic length into and out of malloc'd objects of
// symbolic size is modelled without __memcpy_impl's byte loop, so --unwind 2
// does not cut it short.
#include <stdlib.h>
#include <string.h>
unsigned nondet_uint(void);
char nondet_char(void);

int main(void)
{
  unsigned n = nondet_uint(), k = nondet_uint(), m = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 24 && k <= n && m <= n - k && m <= 4);
  char src[4] = {nondet_char(), nondet_char(), nondet_char(), nondet_char()};
  char *out = malloc(n);
  __ESBMC_assume(out != NULL);
  memset(out, 0, n);
  memcpy(out + k, src, m);
  unsigned i = nondet_uint();
  __ESBMC_assume(i < n);
  __ESBMC_assert(out[i] == (i >= k && i - k < m ? src[i - k] : 0), "copied");
  char *dup = malloc(n);
  __ESBMC_assume(dup != NULL);
  memcpy(dup, out, n);
  __ESBMC_assert(dup[i] == out[i], "duplicated");
  free(out);
  free(dup);
  return 0;
}
