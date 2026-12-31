/* #12005: --interval-analysis keeps no interval for a global that a call
 * nested in helper() may write. */
#include <assert.h>

void set(void);

int g;

void helper(void)
{
  set();
}

int main(void)
{
  g = 1;
  helper();
  if (g > 5)
    assert(0);
  return 0;
}
