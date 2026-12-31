#include <cassert>

int main()
{
  short s = 0;
  long long wide = (s -= 1u);
  assert(wide != s);
  return 0;
}
