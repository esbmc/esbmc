#include <cassert>
#include <tuple>
#include <type_traits>
#include <utility>

using T = std::tuple<int &, int>;
static_assert(
  std::is_same<decltype(std::get<0>(std::declval<T>())), int &>::value,
  "");
static_assert(
  std::is_same<decltype(std::get<1>(std::declval<T>())), int &&>::value,
  "");

int main()
{
  int a = 1, b = 2;
  std::get<1>(std::tie(a, b)) = 7;
  assert(a == 1 && b == 7);

  auto [x, y] = std::tie(a, b);
  x = 4;
  assert(a == 4 && y == 7);

  const std::tuple<int &, int> c(a, 3);
  std::get<0>(std::move(c)) = 9;
  assert(a == 9 && std::get<1>(std::move(c)) == 3);
}
