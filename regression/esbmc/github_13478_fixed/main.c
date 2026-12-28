/* #13478: copying part of a fixed-size array on one path only, so the solver
 * needs the whole updated array. */
#include <assert.h>
#include <string.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  int a[1100], b[1100];
  _Bool c = nondet_bool();
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 32);
  int last = a[1099];
  if (c)
    memcpy(a + 2, b, 32 * sizeof(int));
  assert(!c || a[i + 2] == b[i]);
  assert(a[1099] == last);
  return 0;
}
