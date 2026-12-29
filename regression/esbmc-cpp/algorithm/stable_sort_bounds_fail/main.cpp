#include <cassert>
#include <algorithm>

int main()
{
  int a[3] = {3, 1, 2};
  std::stable_sort(a, a + 3);
  assert(a[0] == 3);
}
