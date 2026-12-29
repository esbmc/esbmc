/* The model answers i <= 3, which holds when the loop is first reached and
 * would hide the bug, but is not preserved. PDR must reject it. */
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0;

  while (i < n)
    i++;

  assert(i <= 3);
  return 0;
}
