#include <cassert>

struct Point
{
  char tag;
  int x;

  Point operator+(Point other) const
  {
    return Point{tag, x + other.x};
  }
};

int main()
{
  Point a{'a', 1}, b{'b', 2};
  assert((a + b).x == 2);
}
