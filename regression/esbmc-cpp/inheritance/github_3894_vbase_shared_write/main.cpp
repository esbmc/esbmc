// esbmc/esbmc#3894: both paths to a shared virtual base reach the same
// storage, including through a base constructor and an implicit copy.
#include <cassert>

struct V
{
  int v = 1;
};
struct B : virtual V
{
  int b = 2;
  void set(int x)
  {
    v = x;
  }
};
struct C : virtual V
{
  int c = 3;
  int get()
  {
    return v;
  }
};
struct D : B, C
{
  int d = 4;
};
struct P
{
  int p = 9;
};
struct E : P, B
{
};

int main()
{
  D d;
  d.set(7);
  assert(d.get() == 7);
  assert(d.v == 7);
  assert(d.b == 2 && d.c == 3 && d.d == 4);

  C *cp = &d;
  B *bp = &d;
  bp->set(5);
  assert(cp->get() == 5);

  D copy = d;
  copy.set(6);
  assert(d.get() == 5 && copy.get() == 6);

  E e;
  e.set(3);
  assert(e.v == 3 && e.p == 9 && e.b == 2);
  return 0;
}
