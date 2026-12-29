#include <cassert>
#include <algorithm>

int main()
{
  int a[3] = {1, 2, 3}, b[3] = {3, 3, 1};
  assert(std::is_permutation(a, a + 3, b));
}
