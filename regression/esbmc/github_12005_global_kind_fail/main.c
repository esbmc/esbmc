/* #12005: the inductive step may not assume that a global keeps its initial
 * value when an earlier iteration calls a function with no body. */
#include <assert.h>

void set(void);

int g = 0;

int main(void)
{
  unsigned i = 0;
  while (1)
  {
    assert(i < 5 || g == 0);
    if (i == 2)
      set();
    if (i < 8)
      i++;
  }
}
