#include <cassert>
#include <tuple>
#include <utility>

int nondet_int();

template <std::size_t... I>
std::tuple<decltype((void)I, 0)...> zeros(std::index_sequence<I...>)
{
  return std::tuple<decltype((void)I, 0)...>();
}

int main()
{
  auto x = zeros(std::make_index_sequence<257>());
  auto y = zeros(std::make_index_sequence<257>());
  int a = nondet_int();
  std::get<256>(x) = a;
  assert((x == y) == (a == 1));
  assert((y < x) == (0 < a));
  x.swap(y);
  assert(std::get<256>(y) == a);
}
