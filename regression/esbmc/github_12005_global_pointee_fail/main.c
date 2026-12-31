/* #12005: a function with no body may write through a global pointer. */
#include <assert.h>

void set(void);

int *p;

int main(void)
{
  int x = 1;
  p = &x;
  set();
  assert(x == 1);
  return 0;
}
