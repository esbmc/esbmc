#include <cassert>
#include <algorithm>

int main()
{
  int a[3] = {3, 2, 1};
  std::prev_permutation(a, a + 3);
  assert(a[1] == 2);
}
