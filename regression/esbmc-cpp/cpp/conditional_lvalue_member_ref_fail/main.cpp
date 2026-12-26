#include <cassert>
extern int nondet_int();
struct A { int h; };
struct B { int g; A t; };
int main()
{
  B x{1, {0}}, y{1, {0}};
  int &r = (nondet_int() ? x : y).t.h;
  r = 5;
  assert(x.t.h == 5);
}
