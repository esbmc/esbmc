#include <cassert>
#include <memory>

struct Point
{
  int x, y;
  Point(int a, int b) : x(a), y(b)
  {
  }
};

int main()
{
  std::allocator<Point> a;
  Point *p = a.allocate(1);
  assert(std::construct_at(p, 1, 2) == p);
  assert(p->x == 1 && p->y == 2);
  std::destroy_at(p);
  a.deallocate(p, 1);

  int pair[2] = {1, 2};
  std::destroy_at(&pair);
}
