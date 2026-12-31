#include <cassert>

struct Item
{
  int x = 3;
  int y = x + 1;
  int twice() const
  {
    return x * 2;
  }
  int z = twice();
};

struct Outer
{
  int x = 1;
  Item item{x};
  int last = item.y;
};

struct User
{
  int x = 100;
  int k;
  explicit User(int v) : k(v)
  {
  }
  int make() const
  {
    Item i{k};
    return i.y;
  }
};

Item global{7};

int main()
{
  Item a{5};
  assert(a.x == 5 && a.y == 6 && a.z == 10);
  Item b{1, 9};
  assert(b.y == 9 && b.z == 2 && global.y == 8);
  assert(User(20).make() == 21);
  Outer o{8};
  assert(o.item.y == 9 && o.last == 9);
}
