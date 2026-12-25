#include <cassert>

bool nondet_bool();

struct A
{
  int g;
  int h;
};

struct B
{
  int g;
  A t;
};

int main()
{
  B w{1, {0, 0}}, y[2] = {{1, {0, 0}}, {1, {0, 0}}};
  bool c = nondet_bool();
  B *p = c ? &w : &y[1];
  int &r = (p->*(&B::t)).h;
  r = 5;
  assert(y[0].t.h == 0);
  assert(c ? w.t.h == 5 && y[1].t.h == 0 : w.t.h == 0 && y[1].t.h == 5);
}
