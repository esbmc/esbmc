#include <cassert>
#include <compare>

struct Shape
{
  int id;
  virtual ~Shape() = default;
  virtual std::strong_ordering operator<=>(const Shape &) const = default;
};

int main()
{
  Shape a, b;
  a.id = 1;
  b.id = 2;
  assert(a == b);
}
