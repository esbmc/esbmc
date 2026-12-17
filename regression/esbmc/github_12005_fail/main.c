/* GitHub #12005: under --havoc-undefined-functions a call to a function with
 * no body may change the object its pointer argument points to. */
#include <assert.h>

void set(int *p);

int main(void)
{
  int x = 0;
  set(&x);
  assert(x == 0);
  return 0;
}
