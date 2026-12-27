/* #12005: a function-pointer call to a function with no body may write through its argument. */
#include <assert.h>

void set(int *p);

int main(void)
{
  void (*f)(int *) = set;
  int x = 7;
  f(&x);
  assert(x == 7);
  return 0;
}
