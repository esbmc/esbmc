#include <cassert>
#include <tuple>

int main()
{
  int a = 1, b = 2;
  std::tuple<int &> x(a), y(b);
  x.swap(y);
  assert(a == 2 && b == 1);

  int c = 3, d = 4;
  std::tuple<int &, int> u(c, 5), v(d, 6);
  u.swap(v);
  assert(c == 4 && d == 3);
  assert(std::get<1>(u) == 6 && std::get<1>(v) == 5);

  std::tuple<int, int> p(7, 8), q(9, 10);
  p.swap(q);
  assert(std::get<0>(p) == 9 && std::get<1>(q) == 8);
  return 0;
}
