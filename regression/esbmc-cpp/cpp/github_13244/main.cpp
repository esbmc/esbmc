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
  assert(c.t.t.h == 5);

  B C::*p = &C::t;
  A B::*q = &B::t;
  ((c.*p).*q).h = 6;
  assert(c.h == 1 && c.t.h == 2 && c.t.t.h == 6);
}
