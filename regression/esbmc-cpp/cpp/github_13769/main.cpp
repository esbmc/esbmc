// #13769: &Derived::number for an inherited member has type int Base::*.
#include <cassert>

struct Base
{
  int number;
};

struct Derived : Base
{
  int extra;
};

int main()
{
  int Base::*member = &Derived::number;
  Derived d;
  d.number = 1;
  d.extra = 2;
  Derived *p = &d;
  p->*member = 7;
  assert(d.*member == 7);
  assert(d.number == 7 && d.extra == 2);
  return 0;
}
