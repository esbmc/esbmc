#include <cassert>
struct A
{
  int h;
};
struct B
{
  int h;
  A t;
};
struct C
{
  int h;
  B t;
};

int main()
{
  C c{1, {2, {3}}};
  A &a = (c.*(&C::t)).*(&B::t);
  a.h = 5;
  assert(c.t.t.h == 3);
}
