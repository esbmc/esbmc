#include <cassert>
#include <algorithm>

int main()
{
  int a[3] = {1, 2, 4};
  std::random_shuffle(a, a + 3);
  assert(a[0] == 1);
}
