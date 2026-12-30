#include <cassert>
#include <algorithm>
#include <vector>

int main()
{
  int a[3] = {3, 1, 2};
  std::stable_sort(a, a + 3);
  assert(a[0] == 1 && a[1] == 2 && a[2] == 3);

  std::vector<int> v;
  v.push_back(2);
  v.push_back(1);
  std::stable_sort(v.begin(), v.end());
  assert(v[0] == 1 && v[1] == 2);
}
