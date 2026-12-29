#include <cassert>
#include <algorithm>

int main()
{
  int a[5] = {1, 2, 3, 4, 5};
  int *moved = std::rotate(a, a + 3, a + 5);
  assert(moved == a + 2 && *moved == 1);
  assert(a[0] == 4 && a[1] == 5 && a[3] == 2 && a[4] == 3);

  assert(std::rotate(a, a, a + 5) == a + 5);
  assert(std::rotate(a, a + 5, a + 5) == a);
  assert(a[0] == 4 && a[4] == 3);
}
