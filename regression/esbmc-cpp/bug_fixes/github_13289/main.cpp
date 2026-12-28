#include <cassert>
#include <tuple>
#include <utility>

struct M
{
  int v;
  M(int x) : v(x)
  {
  }
  M(const M &o) : v(o.v)
  {
  }
  M(M &&o) : v(o.v)
  {
    o.v = 0;
  }
  M &operator=(const M &o)
  {
    v = o.v;
    return *this;
  }
  M &operator=(M &&o)
  {
    v = o.v;
    o.v = 0;
    return *this;
  }
};

int main()
{
  M m(3);
  auto t = std::make_tuple(std::move(m));
  assert(m.v == 0);
  assert(std::get<0>(t).v == 3);

  // An lvalue is still copied.
  M k(4);
  auto u = std::make_tuple(k);
  assert(k.v == 4);
  assert(std::get<0>(u).v == 4);

  std::tuple<M, int> a(M(5), 1);
  std::tuple<M, int> b(std::move(a));
  assert(std::get<0>(a).v == 0);
  assert(std::get<0>(b).v == 5);

  std::tuple<M, int> c(M(6), 2);
  b = std::move(c);
  assert(std::get<0>(c).v == 0);
  assert(std::get<0>(b).v == 6);
  assert(std::get<1>(b) == 2);

  // A tuple of references still binds and assigns through them.
  int x = 1, y = 2;
  std::tie(x, y) = std::make_tuple(7, 8);
  assert(x == 7 && y == 8);
  std::tuple<int &> r(x);
  std::get<0>(r) = 9;
  assert(x == 9);
}
