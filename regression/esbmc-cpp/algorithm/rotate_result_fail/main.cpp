#include <cassert>
#include <algorithm>

int main()
{
  int a[3] = {1, 2, 3};
  std::rotate(a, a + 3, a + 3);
  assert(a[0] == 3);
}
