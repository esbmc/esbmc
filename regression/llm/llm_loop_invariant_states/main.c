/* The scripted model only finds the invariant once the feedback shows it the
 * states that refute its first answer. */
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, x = 0;

  while (i < n)
  {
    x = x + 2;
    i++;
  }

  assert(x == 2 * n);
  return 0;
}
