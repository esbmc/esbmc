#include <assert.h>

int main(void)
{
  int x = 1;
  int *p = &x;
  assert(*p == 0 && "dereference failure");
  return 0;
}
