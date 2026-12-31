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

int &f(B &b)
{
  return (b.*(&B::t)).h;
}

int &g(C *c)
{
  return ((c->*(&C::t)).*(&B::t)).h;
}

int main()
{
  B b{1, {2}};
  f(b) = 5;
  assert(b.h == 1 && b.t.h == 5);

  C c{1, {2, {3}}};
  g(&c) = 7;
  assert(c.h == 1 && c.t.h == 2 && c.t.t.h == 7);
}
