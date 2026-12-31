#include <cassert>

struct Point
{
  int x;
  int data[2];
};
struct Shape
{
  virtual int area()
  {
    return 0;
  }
};
struct Tag
{
  int id;
};

// The bases are not the first part of the object, and one has a vptr.
struct Box : Shape, Tag, Point
{
  int side;
  Box(int s) : Tag{s + 1}, Point{s, {1, 2}}, side(x)
  {
  }
  int area() override
  {
    return side * side;
  }
};

struct Zero : Point
{
  Zero() : Point()
  {
  }
};

struct Left : virtual Tag
{
  Left() : Tag{1}
  {
  }
};
struct Right : Left
{
  Right() : Tag{2}
  {
  }
};

struct Owner
{
  int *p;
  Owner(int v) : p(new int(v))
  {
  }
  ~Owner()
  {
    delete p;
  }
  Owner(const Owner &) = delete;
};
struct Pair
{
  Owner owner;
  int n;
};
struct Held : Pair
{
  Held(int v) : Pair{{v}, 3}
  {
  }
};

int main()
{
  Box box(5);
  Shape &shape = box;
  assert(box.id == 6 && box.x == 5 && box.data[1] == 2);
  assert(shape.area() == 25);
  Zero zero;
  assert(zero.x == 0 && zero.data[1] == 0);
  Left left;
  Right right;
  assert(left.id == 1 && right.id == 2);
  Held held(7);
  assert(*held.owner.p == 7 && held.n == 3);
}
