#include <cassert>

int seven()
{
  return 7;
}

int main()
{
  int (*const &f)() = seven;
  assert(f() == 8);
}
