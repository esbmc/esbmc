#include <cassert>
struct Base
{
  int other;
  int number;
};
struct Derived : Base
{
  int own;
};

int read(const Derived &d, int Base::*m)
{
  return d.*m;
}

int main()
{
  int Base::*member = &Derived::number;
  Derived d;
  d.other = 1;
  d.number = 2;
  d.own = 3;
  d.*member = 5;
  assert(d.other == 1 && d.number == 5 && d.own == 3);
  assert(read(d, &Derived::number) == 5);
  Base b;
  b.other = 1;
  b.number = 7;
  assert(b.*member == 7);
}
