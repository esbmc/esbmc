/* #12005: the inductive step may not assume that a global keeps its initial
 * value when an earlier iteration calls a function with no body, but the
 * forward condition proves a bounded loop over a static one. */
#include <assert.h>

void set(void);

static int g = 0;

int main(void)
{
  unsigned i = 0;
  while (i < 8)
  {
    assert(i < 5 || g == 0);
    if (i == 2)
      set();
    i++;
  }
}
