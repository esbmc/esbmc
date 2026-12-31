/* GitHub #12005: by default a call to a function with no body writes no
 * memory, and the warning says so. */
#include <assert.h>

void set(int *p);

int main(void)
{
  int x = 0;
  set(&x);
  assert(x == 0);
  return 0;
}
