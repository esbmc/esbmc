/* Plain --ts-pdr reaches its frame limit here. When it keeps finding
 * counterexamples to induction, the scripted model answers the lemmas that
 * close the proof. */
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, x = 0, y = 0;

  while (i < n)
  {
    if (i % 2 == 0)
      x++;
    else
      y++;
    i++;
  }

  assert(x + y == n);
  return 0;
}
