#include <cassert>

struct Point
{
  char tag;
  int x;

  Point operator+(Point other) const
  {
    return Point{tag, x + other.x};
  }
  Point next() const
  {
    return {tag, x + 1};
  }
  static Point zero()
  {
    return Point{};
  }
  Point last() const
  {
    Point all[2] = {{tag, 1}, {tag, 2}};
    return all[1];
  }
};

template <class T>
struct Derived : Point
{
  T value;

  Derived negated() const
  {
    return Derived{{tag, -x}, -value};
  }
};

union Word
{
  char c;
  int i;

  Word copy() const
  {
    return Word{c};
  }
};

int main()
{
  Point a{'a', 1}, b{'b', 2};
  assert((a + b).x == 3 && (a + b).tag == 'a');
  assert(a.next().x == 2 && Point::zero().x == 0 && b.last().x == 2);

  Derived<int> d{{'d', 4}, 5};
  assert(d.negated().x == -4 && d.negated().value == -5);

  Word w{'w'};
  assert(w.copy().c == 'w');
}
