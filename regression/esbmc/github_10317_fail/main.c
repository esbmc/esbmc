#include <assert.h>

int nondet_int(void);

int main(void)
{
  int x;
  int y = nondet_int();
  if (y == 42)
    x = y;
  assert(x != 42);
  return 0;
}
