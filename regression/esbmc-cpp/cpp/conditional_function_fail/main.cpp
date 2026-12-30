#include <cassert>

int seven()
{
  return 7;
}

int eight()
{
  return 8;
}

int main()
{
  int n = 2;
  int (*f)() = n == 2 ? seven : eight;
  assert(f() == 8);
}
