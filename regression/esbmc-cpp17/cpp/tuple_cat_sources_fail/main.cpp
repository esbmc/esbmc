#include <cassert>
#include <tuple>
#include <utility>

int nondet_int();

int copies = 0;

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
  }
};

int main()
{
  int a = nondet_int(), b = nondet_int();
  std::tuple<Element, Element> x(a, b);
  std::tuple<> empty;
  copies = 0;
  auto t = std::tuple_cat(empty, std::move(x), std::make_tuple(b));
  assert(std::get<1>(t).value == b && std::get<2>(t) == b);
  assert(copies != 0); // both elements are moved
}
