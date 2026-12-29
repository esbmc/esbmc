#include <cassert>
#include <tuple>
#include <type_traits>
#include <utility>

int nondet_int();

int copies = 0, moves = 0;

struct Element
{
  int value;
  Element(int value) : value(value)
  {
  }
  Element(const Element &other) : value(other.value)
  {
    ++copies;
  }
  Element(Element &&other) : value(other.value)
  {
    ++moves;
  }
};

int main()
{
  static_assert(std::is_same<decltype(std::tuple_cat()), std::tuple<>>::value);
  std::tuple<> empty;
  static_assert(
    std::is_same<decltype(std::tuple_cat(empty, empty)), std::tuple<>>::value);

  int a = nondet_int(), b = nondet_int(), c = nondet_int();

  // Every position comes from the right argument and the right element of it.
  auto order = std::tuple_cat(
    empty,
    std::make_tuple(a),
    std::make_pair(b, c),
    empty,
    std::make_tuple(c),
    std::make_tuple(b),
    std::make_tuple(a, b, c),
    empty);
  assert(order == std::make_tuple(a, b, c, c, b, a, b, c));

  // An lvalue argument is copied once per element, an rvalue is moved once.
  std::tuple<Element, int> x(a, 1);
  const std::tuple<Element> y(b);
  std::tuple<Element> z(c);
  copies = moves = 0;
  auto t = std::tuple_cat(x, y, std::move(z));
  assert(copies == 2 && moves == 1);
  assert(std::get<0>(t).value == a && std::get<2>(t).value == b);
  assert(std::get<3>(t).value == c);

  // A reference element still names the object it named.
  auto refs = std::tuple_cat(std::tie(a, b), std::forward_as_tuple(c));
  std::get<1>(refs) = 5;
  assert(b == 5 && &std::get<0>(refs) == &a && &std::get<2>(refs) == &c);
}
