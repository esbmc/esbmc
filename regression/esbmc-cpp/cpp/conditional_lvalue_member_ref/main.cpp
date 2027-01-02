#include <cassert>
extern int nondet_int();
struct A { int h; };
struct B { int g; A t; int v[2]; };
int main()
{
  B x{1, {0}, {0, 0}}, y{1, {0}, {0, 0}};
  // A reference to a member of a conditional lvalue.
  int c = nondet_int();
  int &s = (c ? x : y).t.h;
  s = 7;
  assert(x.t.h + y.t.h == 7);
  assert(&s == (c ? &x.t.h : &y.t.h));
  assert((c ? x : y).t.h == 7);
  // A reference to an element of an array member of a conditional lvalue.
  int &e = (nondet_int() ? x : y).v[1];
  e = 3;
  assert(x.v[1] + y.v[1] == 3);
}
