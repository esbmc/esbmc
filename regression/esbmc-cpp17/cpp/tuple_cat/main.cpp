#include <cassert>
#include <memory>
#include <tuple>

int main()
{
  auto t = std::tuple_cat(
    std::make_tuple(1), std::make_tuple(2.5, 'c'), std::make_tuple());
  assert(t == std::make_tuple(1, 2.5, 'c'));

  assert(std::get<int>(t) == 1 && std::get<char>(t) == 'c');
  std::get<int>(t) = 4;
  assert(std::get<0>(t) == 4);

  auto moved =
    std::tuple_cat(std::make_tuple(std::make_unique<int>(3)), std::tuple<>());
  assert(*std::get<0>(moved) == 3);

  int n = 1;
  std::get<0>(std::forward_as_tuple(n)) = 2;
  assert(n == 2);

  auto a = std::make_tuple(1, 'a'), b = std::make_tuple(2, 'b');
  std::swap(a, b);
  assert(std::get<0>(a) == 2 && std::get<1>(b) == 'a');
}
