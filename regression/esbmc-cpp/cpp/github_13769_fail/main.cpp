// #13769: a wrong value read through int Base::* = &Derived::number fails.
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
  assert(d.*member == 2);
  return 0;
}
