#include <cassert>
#include <memory>
#include <utility>

int main()
{
  int a = 1;
  assert(std::exchange(a, 5) == 1 && a == 5);

  std::unique_ptr<int> p(new int(3));
  std::unique_ptr<int> q = std::exchange(p, nullptr);
  assert(!p && *q == 3);

  int x[2][2] = {{1, 2}, {3, 4}};
  int y[2][2] = {{5, 6}, {7, 8}};
  std::swap(x, y);
  assert(x[1][0] == 7 && y[0][1] == 2);
}
