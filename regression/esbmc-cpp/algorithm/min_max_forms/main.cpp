#include <algorithm>
#include <cassert>

struct point
{
  int x, y;
};

bool left_of(const point &a, const point &b)
{
  return a.x < b.x;
}

bool greater(int a, int b)
{
  return a > b;
}

int main()
{
  point p = {1, 1}, q = {1, 2};
  assert(&std::min(p, q, left_of) == &p);
  assert(&std::max(p, q, left_of) == &p);

  assert(std::min({3, 1, 2}) == 1 && std::max({3, 5, 2}) == 5);
  assert(std::min({3, 1, 2}, greater) == 3);
  assert(std::minmax({3, 1, 2}).second == 3);

  int a[4] = {2, 1, 3, 1};
  assert(std::minmax_element(a, a + 4, greater).first == a + 2);
  assert(std::minmax_element(a, a + 4, greater).second == a + 3);
}
