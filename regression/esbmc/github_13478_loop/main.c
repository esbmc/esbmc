/* #13478: the summary of a loop that fills a variable-length array. */
#include <assert.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n > 0 && n <= 5);
  int a[n];
  a[0] = 0;
  _Bool c = nondet_bool();
  if (c)
    for (unsigned i = 0; i < n; i++)
      a[i] = 3;
  assert(!c || a[n - 1] == 3);
  return 0;
}
