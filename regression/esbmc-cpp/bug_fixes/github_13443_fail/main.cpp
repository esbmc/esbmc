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
  assert(std::get<0>(u).k == 1);
}
