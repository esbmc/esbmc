#include <cassert>
#include <tuple>

struct S
{
  int v;
  S() : v(7)
  {
  }
};

int main()
{
  std::tuple<int, int> a;
  assert(std::get<0>(a) == 0);
  assert(std::get<1>(a) == 0);

  std::tuple<int, double, bool, int *> b;
  assert(std::get<0>(b) == 0);
  assert(std::get<1>(b) == 0.0);
  assert(!std::get<2>(b));
  assert(std::get<3>(b) == nullptr);

  std::tuple<S, int> c;
  assert(std::get<0>(c).v == 7);
  assert(std::get<1>(c) == 0);

  std::tuple<int, std::tuple<int, char>> d;
  assert(std::get<0>(d) == 0);
  assert(std::get<0>(std::get<1>(d)) == 0);
  assert(std::get<1>(std::get<1>(d)) == 0);
}
