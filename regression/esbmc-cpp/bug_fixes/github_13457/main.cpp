#include <cassert>
#include <tuple>
#include <type_traits>
int inc(int x)
{
  return x + 1;
}
struct Holder
{
  int (*f)(int);
  Holder(int (&g)(int)) : f(g)
  {
  }
};
int main()
{
  std::decay<decltype((inc))>::type f = inc;
  static_assert(std::is_same<decltype(f), int (*)(int)>::value, "");
  assert(f(1) == 2);
  auto t = std::make_tuple(inc, 1);
  assert(std::get<0>(t)(std::get<1>(t)) == 2);
  Holder h(inc);
  assert(h.f(2) == 3);
}
