#include <cassert>
#include <tuple>
#include <utility>
struct Any
{
  int from_int;
  Any(int) : from_int(1)
  {
  }
  template <typename T>
  Any(const T &) : from_int(0)
  {
  }
};
int main()
{
  std::tuple<Any> t(Any(3));
  std::tuple<Any> u(t);
  assert(std::get<0>(u).from_int == 1);
  std::tuple<Any> v(std::move(t));
  assert(std::get<0>(v).from_int == 1);
  std::tuple<int> w(4);
  std::tuple<int> x(w);
  assert(std::get<0>(x) == 4);
}
