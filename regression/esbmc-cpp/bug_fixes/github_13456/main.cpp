#include <cassert>
#include <tuple>
int main()
{
  std::tuple t(1, 2L);
  static_assert(std::is_same<decltype(t), std::tuple<int, long>>::value, "");
  std::tuple u(t);
  static_assert(std::is_same<decltype(u), std::tuple<int, long>>::value, "");
  std::tuple v(3.5, 'c', t);
  assert(
    std::get<1>(t) == 2 && std::get<0>(v) == 3.5 &&
    std::get<1>(std::get<2>(v)) == 2);
  std::tuple w = std::make_tuple(7);
  assert(std::get<0>(w) == 7);
}
