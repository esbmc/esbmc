#include <cassert>

int a, b, c;
int *p;

int f()
{
  p = &b;
  return 1;
}

int main()
{
  p = &c;
  *p = f();
  assert(c == 0);
  assert(b == 1);
  return 0;
}
