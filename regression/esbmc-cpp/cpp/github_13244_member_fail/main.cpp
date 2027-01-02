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

int &f(B &b)
{
  return (b.*(&B::t)).h;
}

int main()
{
  B b{1, {2}};
  f(b) = 5;
  assert(b.t.h == 2);
}
