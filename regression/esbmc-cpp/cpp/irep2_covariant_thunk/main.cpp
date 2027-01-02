#include <cassert>

struct A
{
  int a = 1;
};

struct B
{
  int b = 2;
  virtual ~B() {}
  virtual B *self() { return this; }
};

struct C : A, B
{
  int c = 3;
  C *self() override { return this; }
};

int main()
{
  C obj;
  B *base = &obj;
  B *r = base->self();
  assert(r == static_cast<B *>(&obj));
  assert(r->b == 2);
  return 0;
}
