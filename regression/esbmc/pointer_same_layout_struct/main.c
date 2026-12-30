#include <assert.h>

struct A
{
  int x;
};
struct B
{
  int x;
};
struct PA
{
  struct A *p;
};
struct PB
{
  struct B *p;
};

int main()
{
  struct A a = {5};
  struct B b = {7};

  struct B *scalar;
  *(struct A **)&scalar = &a;
  assert(scalar->x == 5);

  struct PA src = {&a};
  struct PB copy;
  *(struct PA *)&copy = src;
  assert(copy.p->x == 5);
  copy.p->x = 9;
  assert(a.x == 9);

  struct PB other = {&b};
  struct PA read = *(struct PA *)&other;
  assert(read.p->x == 7);
}
