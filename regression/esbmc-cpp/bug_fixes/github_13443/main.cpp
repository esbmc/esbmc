#include <cassert>
#include <tuple>
struct Any
{
  int k;
  Any(int) : k(1)
  {
  }
  template <class T>
  Any(const T &) : k(2)
  {
  }
};
int main()
{
  const std::tuple<int> t(5);
  std::tuple<Any> u(t);
  assert(std::get<0>(u).k == 2);
  std::tuple<int> s(6);
  std::tuple<Any> v(s);
  assert(std::get<0>(v).k == 2);
  std::tuple<long, double> w(std::tuple<int, int>(1, 2));
  assert(std::get<0>(w) == 1 && std::get<1>(w) == 2.0);
}
