#include <cassert>
#include <tuple>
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
  assert(std::get<0>(u).from_int == 0);
}
