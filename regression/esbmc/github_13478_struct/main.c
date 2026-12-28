/* #13478: an array of structs is flattened without --array-flattener too. */
#include <assert.h>
#include <string.h>
struct s { int x; int y; };
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  struct s a[1100], b[1100];
  _Bool c = nondet_bool();
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 32);
  if (c)
    memcpy(a + 2, b, 32 * sizeof(struct s));
  assert(!c || a[i + 2].x == b[i].x);
  return 0;
}
