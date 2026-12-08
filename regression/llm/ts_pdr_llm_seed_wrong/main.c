/* The model claims i <= 3, which holds at entry but is not preserved. */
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
