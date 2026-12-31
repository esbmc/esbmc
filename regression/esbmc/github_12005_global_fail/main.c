/* #12005: a function with no body may write any global with external linkage. */
#include <assert.h>

void set(void);

int g = 1;

int main(void)
{
  set();
  assert(g == 1);
  return 0;
}
