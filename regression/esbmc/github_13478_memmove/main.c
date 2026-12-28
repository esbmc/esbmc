/* #13478: an overlapping copy merged with its own source: each index read
 * gives a new shifted one, so defining the elements must stop. */
#include <assert.h>
#include <string.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  int a[1100];
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 1000);
  int old = a[i];
  _Bool c = nondet_bool();
  if (c)
    memmove(a + 1, a, 1050 * sizeof(int));
  assert(c ? a[i + 1] == old : a[i] == old);
  return 0;
}
