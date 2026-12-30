#include <algorithm>
#include <cassert>
#include <vector>

bool greater(int a, int b)
{
  return a > b;
}

int main()
{
  int a[3] = {3, 2, 1};
  assert(std::prev_permutation(a, a + 3));
  assert(a[0] == 3 && a[1] == 1 && a[2] == 2);

  int first[3] = {1, 2, 3};
  assert(!std::prev_permutation(first, first + 3));
  assert(first[0] == 3 && first[1] == 2 && first[2] == 1);

  int b[3] = {1, 2, 3};
  assert(std::prev_permutation(b, b + 3, greater));
  assert(b[0] == 1 && b[1] == 3 && b[2] == 2);

  std::vector<int> v;
  v.push_back(2);
  v.push_back(1);
  assert(std::prev_permutation(v.begin(), v.end()));
  assert(v[0] == 1 && v[1] == 2);
}
