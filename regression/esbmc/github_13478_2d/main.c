/* #13478: the indices of a two-dimensional array are flattened. */
#include <assert.h>
#include <string.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  int a[1100][3], b[1100][3];
  _Bool c = nondet_bool();
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 32);
  if (c)
    memcpy(a + 2, b, 32 * sizeof(a[0]));
  assert(!c || a[i + 2][1] == b[i][1]);
  return 0;
}
