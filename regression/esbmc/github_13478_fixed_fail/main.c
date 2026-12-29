/* #13478: only the claim about an element past the copy fails. */
#include <assert.h>
#include <string.h>
_Bool nondet_bool(void);
unsigned nondet_uint(void);
int main(void)
{
  int a[1100], b[1100];
  _Bool c = nondet_bool();
  unsigned i = nondet_uint();
  __ESBMC_assume(i < 33);
  if (c)
    memcpy(a + 2, b, 32 * sizeof(int));
  assert(!c || i == 32 || a[i + 2] == b[i]);
  assert(!c || a[i + 2] == b[i]);
  return 0;
}
