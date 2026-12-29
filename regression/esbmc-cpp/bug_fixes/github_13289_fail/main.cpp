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
};

int main()
{
  M m(3);
  auto t = std::make_tuple(std::move(m));
  assert(m.v == 3);
}
