#include <any>
#include <cassert>
#include <tuple>

int main()
{
  // Converting constructor: each element comes from the matching element.
  std::tuple<int, int> a(1, 2);
  std::tuple<int, std::any> b(a);
  assert(std::get<0>(b) == 1);
  assert(std::any_cast<int>(std::get<1>(b)) == 2);

  // Forwarding constructor: a tuple argument is an element, not its source.
  std::tuple<std::any> c(std::any(3));
  std::tuple<int, std::any> d(1, c);
  assert(std::any_cast<int>(&std::get<1>(d)) == nullptr);
  assert(std::any_cast<std::tuple<std::any>>(&std::get<1>(d)) != nullptr);

  std::tuple<int, int, int> e(4, 5, 6);
  std::tuple<int, std::any, std::any> f(e);
  assert(std::any_cast<int>(std::get<1>(f)) == 5);
  assert(std::any_cast<int>(std::get<2>(f)) == 6);
}
