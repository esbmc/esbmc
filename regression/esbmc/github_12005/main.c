/* GitHub #12005: under --havoc-undefined-functions a call to a function with
 * no body writes only what its non-const pointer arguments reach. */
#include <assert.h>

void peek(const int *p);
void set(int *p);

int main(void)
{
  int x = 0, y = 0;
  peek(&x);
  set(&y);
  assert(x == 0);
  return 0;
}
